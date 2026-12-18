open Base
module Lazy = Utils.Lazy
open Backend_intf
include C_syntax_intf

let _get_local_debug_runtime = Utils.get_local_debug_runtime

[%%global_debug_log_level 0]

(* export OCANNL_LOG_LEVEL_C_SYNTAX=9 to enable debugging into the log_files/ directory. *)
[%%global_debug_log_level_from_env_var "OCANNL_LOG_LEVEL_C_SYNTAX"]

module Tn = Tnode

(** The comment every kernel's definition opens its main logic with: its statements, or -- outlined
    (gh-ocannl-1603) -- the calls to its parts. A test reading a kernel's statements out of its
    generated source starts there ([Test_utils.Generated.main_logic]). *)
let main_logic_marker = "/* Main logic. */"

(* The C compound statement every emitted block takes: [{], then [doc] indented by two on the
   following lines, then [}] on a line of its own. *)
let brace_block doc = PPrint.(lbrace ^^ nest 2 (hardline ^^ doc) ^^ hardline ^^ rbrace)

(* [doc] preceded by the local definitions it reads, when there are any. *)
let after_local_defs local_defs doc =
  if PPrint.is_empty local_defs then doc else PPrint.(local_defs ^^ hardline ^^ doc)

(** Ordered XOR lane masks for one warp-shuffle reduction phase. The renderer and numeric reference
    models consume the same association (gh-ocannl-875). [width] is the active power-of-two prefix,
    either the warp width or the number of staged warp partials; a singleton needs no shuffle. Each
    stage combines a lane with [lane lxor mask] simultaneously. *)
let warp_shuffle_stages ~width =
  if width <= 0 || not (Int.is_pow2 width) then
    invalid_arg "warp_shuffle_stages: width must be a positive power of two";
  let rec halvings mask = if mask = 0 then [] else mask :: halvings (mask / 2) in
  halvings (width / 2)

(** The exponent operands of the [ocannl_powi_*] helpers ([Builtins_cc.integer_power_builtins]):
    [|exponent|] as two unsigned 32-bit words [(lo, hi)] times [2^shift], and whether the exponent
    is negative. Binary decomposition avoids machine-int overflow and narrowing the exponent; an
    integral float of magnitude at least [2^53] keeps its 53-bit mantissa and moves the rest into
    [shift]. The emitter writes exactly these, and a test that calls a helper on the host takes them
    from here. *)
let integer_power_operands exponent =
  let magnitude = Float.abs exponent in
  let magnitude, shift =
    if Float.(magnitude < 0x1p53) then (Int64.of_float magnitude, 0)
    else
      let mantissa, exponent = Float.frexp magnitude in
      (Int64.of_float Float.(mantissa * 0x1p53), exponent - 53)
  in
  ( Stdlib.Int64.logand magnitude 0xffffffffL,
    Stdlib.Int64.shift_right_logical magnitude 32,
    shift,
    Float.(exponent < 0.) )

(* gh-ocannl-344: integer width of the Metal pooled slot table (pool_index, byte_offset per node).
   With [large_models] the per-pool 4 GB cap is lifted (see {!Backends.plan_pool_segments}), so a
   byte offset can exceed [UINT32_MAX] and the slot table -- together with the MSL type the shader
   declares -- must be 64-bit to avoid silent truncation; otherwise 32-bit suffices (offsets are
   capped under 4 GB). This is the single source of truth shared by the codegen (the [const ... *
   __pool_slots] MSL type) and the backend (the [Ctypes] element type), so the two cannot drift.
   [large_models] is a startup-fixed global, read identically when the source is generated and when
   the table is filled. *)
let pool_slot_is_64 () = Utils.settings.large_models
let pool_slot_msl_typ () = if pool_slot_is_64 () then "ulong" else "uint"

(* Opt-in rendering-decline diagnostics (config [schedule_log_declines]; gh-ocannl-474 /
   gh-ocannl-479): one stderr line per decline, naming the kernel, the construct, and the rule that
   failed — when a [Grid] loop fails pool-parallel eligibility ([parallel_grid_safe]) or a
   [Tile_mma] statement falls back from the intrinsic / register-tiled rendering. Complements
   [schedule_log_launches]: that one says what geometry a compile launched, this one says why a
   requested rendering was NOT used (declines are silent by design — the fallback is correct — but
   indistinguishable from the fast path in timings, which already cost one wrong conclusion:
   docs/design/tensorize-mma.md's unverified-T3 episode). *)
let log_declines = lazy (Utils.get_global_flag ~default:false ~arg_name:"schedule_log_declines")

(* How many bytes of [Local]-placement arrays a cc routine may declare on the stack
   (gh-ocannl-1669); past it, {!C_syntax_config.heap_local_arrays} backends declare the rest on the
   heap. The bound is set against the smallest thread stack such an array can land on: libdispatch's
   pool workers get 512 KiB, and so does every secondary thread on macOS -- an OCaml domain (a
   [multidev_cc] device) or systhread calling the routine -- where the 8 MiB main thread was the
   only thing the unbounded declarations had been safe on. A pool-parallel [Grid] loop's privatized
   tiles live on the stack of the thread running the chunk, and the calling thread runs chunks too,
   on top of the routine's function-scope arrays: so a chunk gets half that stack and the function
   scope a quarter, leaving the rest for the frames. These budget the stack; whether a Grid loop
   privatizes at all is [per_chunk_private_bytes_cap]'s call, whose default is the chunk budget, so
   a tile only goes to the heap where that cap was raised. *)
let routine_stack_locals_bytes, chunk_stack_locals_bytes =
  let smallest_thread_stack_bytes = 512 * 1024 in
  (smallest_thread_stack_bytes / 4, smallest_thread_stack_bytes / 2)

(* Per-chunk private tiles are one copy per chunk, so cap their combined footprint per Grid loop
   (declining just keeps the loop serial). Config [cc_grid_private_bytes_cap] (gh-ocannl-474); the
   default is [chunk_stack_locals_bytes], past which a chunk's tiles go to the heap rather than a
   worker's stack (gh-ocannl-1669), so it can be raised whatever the workers' stacks — for instance
   to let a grid-outermost packed GEMM privatize a whole B~ panel per chunk (gh-ocannl-475). Non-
   positive or unparsable values are refused with [Utils.Invalid_config_value] (gh-ocannl-2626)
   rather than silently falling back to the default. At the top level, not inside {!C_syntax},
   because it is also one of the codegen knobs the cc backend's cache-identity tag covers
   (gh-ocannl-572) — the resolved cap must be one value, not two spellings of a default. *)
let per_chunk_private_bytes_cap =
  lazy
    (match Utils.registered_int ~arg_name:"cc_grid_private_bytes_cap" with
    | n when n > 0 -> n
    | n ->
        raise
          (Utils.Invalid_config_value
             {
               key = "cc_grid_private_bytes_cap";
               value = Int.to_string n;
               expected = "a positive integer (bytes)";
             }))

(* Every pool-parallel CPU Grid launch must amortize one native fork/join: a launch whose estimated
   work ([grid_update_count]) is below this floor renders as a serial loop. Repeated inner launches
   pay that fork/join once per enclosing iteration (gh-ocannl-933); a top-level launch pays it once
   per routine call, which still dominates a small kernel -- [narrow_gebp_bench]'s [packmma_par] at
   n <= 32 ran 10x slower than its serial twin on rog's hybrid CPU (gh-ocannl-1564). A fixed IR-work
   floor keeps eligibility independent of the host pool width, so emitted code does not depend on
   the machine. This is a decline heuristic, not a prediction that every admitted loop will speed
   up. Config [cc_grid_min_updates]; 0 (or negative) admits every launch the safety rules admit, the
   fine-grained concurrency stress of [test/operations/cpu_parallel]. Read per compile, so a test
   can flip it between compiles. *)
let default_grid_min_updates =
  match Utils.registered_config_default "cc_grid_min_updates" with
  | Some (Utils.Integer, s) -> (
      match Int.of_string_opt s with
      | Some n -> n
      | None ->
          failwith
            "C_syntax: cc_grid_min_updates has a non-integer default in Utils.config_key_registry")
  | _ ->
      failwith "C_syntax: cc_grid_min_updates must have an Integer row in Utils.config_key_registry"

let grid_min_updates () = Int.max 0 (Utils.registered_int ~arg_name:"cc_grid_min_updates")

(* The launch-work estimate: {!Cost_model.fork_join_updates}, shared with the CPU default
   annotator's per-dispatch gate (gh-ocannl-1458). *)
let grid_update_count ?(cap = default_grid_min_updates) (llc : Low_level.t) =
  Cost_model.fork_join_updates ~cap llc

(* Explicit configuration parses for the CPU thread-pool Grid switches ([cc_parallel_grid],
   [cc_parallel_chunks]): owned here below [context] so [Cc_backend] and [Sketch_families] share one
   parse without [autotune] reaching [Context] (ahrefs/ocannl#852). *)
let parallel_grid_of_string = function
  | "dispatch" -> Some `Dispatch
  | "openmp" -> Some `Openmp
  | "none" | "false" -> Some `None
  | _ -> None

let explicit_parallel_grid () =
  let setting =
    String.lowercase (Utils.get_global_arg ~default:"auto" ~arg_name:"cc_parallel_grid")
  in
  if String.equal setting "auto" then None
  else
    match parallel_grid_of_string setting with
    | Some mode -> Some mode
    | None ->
        invalid_arg ("cc_parallel_grid: expected auto | dispatch | openmp | none, got " ^ setting)

let explicit_parallel_chunks () =
  match Int.of_string @@ Utils.get_global_arg ~default:"0" ~arg_name:"cc_parallel_chunks" with
  | n when n > 0 -> Some n
  | _ -> None

(* gh-ocannl-2213: the test seam handing a test the scope emission oracle its routine compiled with,
   so the test walks [Access_fold]'s [Emitted] mode with the backend's own facts. Off unless a test
   turns it on: each entry holds its procedure family's analyses. *)
let scope_order_oracles_enabled =
  let key : bool ref Stdlib.Domain.DLS.key = Stdlib.Domain.DLS.new_key (fun () -> ref false) in
  fun () -> Stdlib.Domain.DLS.get key

let scope_order_oracles =
  let key : (string * (Low_level.Scope_order.oracle * Low_level.t)) list ref Stdlib.Domain.DLS.key =
    Stdlib.Domain.DLS.new_key (fun () -> ref [])
  in
  fun () -> Stdlib.Domain.DLS.get key

(* Domain-local cells for the five codegen censuses (MMA, peel, per-level render, volatility, Grid),
   held in one record and bracketed together by {!with_compile_census}. {!Context.compile} calls
   {!with_compile_census} around every routine's codegen so the summaries are properties of the
   compiled routine rather than opt-in globals a timing harness must remember to collect
   (gh-ocannl-626). Each census keeps its own enable flag inside the record so the retained
   single-census test brackets ({!with_census}, {!with_peel_census}, {!with_render_census},
   {!with_volatility_census}) and [without_render_census] scope only their own cells when mixed. The
   individual accessors below stay exported only as test seams for the bracket-nesting controls. *)
type census_cells = {
  mma_enabled : bool ref;
  mma : (string * mma_rendering) list ref;
  mma_scopes : string list ref;
  mma_emitted : emitted_mma list ref;
  peel_enabled : bool ref;
  peel : (string * peel_site) list ref;
  render_enabled : bool ref;
  render_loops : loop_render_entry list ref;
  render_stores : store_render_entry list ref;
  volatility_enabled : bool ref;
  volatility : (string * volatility_site) list ref;
  volatility_requested : bool ref;
  grid_enabled : bool ref;
  grid : grid_entry list ref;
  grid_pool_available : bool ref;
}

let census_cells =
  let key : census_cells Stdlib.Domain.DLS.key =
    Stdlib.Domain.DLS.new_key (fun () ->
        {
          mma_enabled = ref false;
          mma = ref [];
          mma_scopes = ref [];
          mma_emitted = ref [];
          peel_enabled = ref false;
          peel = ref [];
          render_enabled = ref false;
          render_loops = ref [];
          render_stores = ref [];
          volatility_enabled = ref false;
          volatility = ref [];
          volatility_requested = ref false;
          grid_enabled = ref false;
          grid = ref [];
          grid_pool_available = ref false;
        })
  in
  fun () -> Stdlib.Domain.DLS.get key

(* Census of [Tile_mma] statement renderings, collected during codegen while [mma_enabled] is on
   (gh-ocannl-479): "the tensorized candidate lost" and "the tensorized candidate never ran
   tensorized" must be distinguishable in tuning logs. Entries are (kernel name, rendering), most
   recent first. *)
let mma_census_enabled () = (census_cells ()).mma_enabled
let mma_census () = (census_cells ()).mma

(* gh-ocannl-1707: the persistent-fragment scopes a compile rendered through the backend's fragment
   hook ([render_mma_fragment_scope]), one kernel name per scope. The per-statement census above
   cannot tell them apart: a [Tile_mma] inside such a scope, one aliased back to its target when the
   hook declines, and one over a shared pad-masked fragment all record [Mma_intrinsics]. *)
let mma_scope_census () = (census_cells ()).mma_scopes

(* gh-ocannl-1092: the emitted intrinsic [Tile_mma] operand triples and active [tf32_matmuls] flag,
   recorded at emission so downstream reporting derives the MMA format from what actually rendered
   rather than guessing from storage precision. *)
let mma_emitted_census () = (census_cells ()).mma_emitted

let is_tensorized_rendering = function
  | Mma_intrinsics | Mma_intrinsics_ldmatrix | Mma_register_tiled -> true
  | Mma_scalar_fallback -> false

let tensorization_name = function
  | Not_requested -> "not-requested"
  | Tensorized -> "tensorized"
  | Scalar_fallback -> "scalar-fallback"

let summarize_census ?(fragment_scopes = 0) ?(emitted_formats = []) renderings =
  let statements = List.length renderings in
  let scalar_fallbacks =
    List.count renderings ~f:(fun (_, r) -> equal_mma_rendering r Mma_scalar_fallback)
  in
  let tensorization =
    if statements = 0 then Not_requested
    else if scalar_fallbacks = statements then Scalar_fallback
    else Tensorized
  in
  { renderings; tensorization; statements; scalar_fallbacks; fragment_scopes; emitted_formats }

let empty_mma_summary = summarize_census []

let merge_mma_summaries summaries =
  summarize_census
    ~fragment_scopes:(List.sum (module Int) summaries ~f:(fun s -> s.fragment_scopes))
    ~emitted_formats:(List.concat_map summaries ~f:(fun s -> s.emitted_formats))
    (List.concat_map summaries ~f:(fun s -> s.renderings))

(** The one-line census a timing report prints beside a measurement (gh-ocannl-626): the
    {!tensorization} label first — a reader scanning a table for a mismatch reads that word, not a
    histogram — then the per-rendering counts. Shared so that every harness that names a variant
    after a rendering says "did this tensorize" the same way; the two bench copies had disagreed
    about the predicate (one counted the fallback, the other tested equality with
    {!Mma_register_tiled}, which false-warns on any GPU backend). *)
let mma_summary_string summary =
  match summary.renderings with
  | [] -> tensorization_name summary.tensorization
  | rs ->
      let counted =
        List.map
          (List.dedup_and_sort (List.map rs ~f:snd) ~compare:compare_mma_rendering)
          ~f:(fun r ->
            Printf.sprintf "%s x%d"
              (Sexp.to_string (sexp_of_mma_rendering r))
              (List.count rs ~f:(fun (_, r') -> equal_mma_rendering r r')))
      in
      Printf.sprintf "%s: %s"
        (tensorization_name summary.tensorization)
        (String.concat ~sep:", " counted)

(* {2 The peel census (gh-ocannl-733)}

   The [Tile_mma] census answers "did this routine tensorize". This one answers the same kind of
   question for the reduction peel — "which DECISION produced this kernel" — which the emitted form
   cannot answer on its own: a nest whose accumulated cell is free of the enclosing index peels BOTH
   levels under a [Confined_to_peel] guard, while one whose cell mentions it peels the inner level
   only, under a [Lane_private_if_separated] guard admitted because the cell separates the lanes
   (gh-ocannl-721). The two render the same localized kernel — one closing store, two node
   subscripts, no foreign store — so a test classifying the emitted code passes over either, whether
   or not the code path it is named for ran.

   Collected exactly where the decision is consumed — [try_localize_serial_reduce],
   [try_warp_reduce] and [try_vectorize_reduce], which all take it from the one [decide_accum_width]
   call of their level (gh-ocannl-754) — and only at sites where localization is a live question
   ([Low_level.has_accumulating_cell] of the level's body — a [Set] reading the very cell it
   writes): a loop with no such recurrence was never a candidate, and censusing it would bury the
   reductions in noise. Not [has_accumulation], which counts every [Local_scope] conservatively and
   so records an ordinary virtualized computation inside a loop as a declined reduction site. *)

let peel_census_enabled () = (census_cells ()).peel_enabled
let peel_census () = (census_cells ()).peel

let is_localized_peel = function
  | Peel_localized _ -> true
  | Peel_ceded _ | Peel_refused _ | Peel_not_attempted _ -> false

let summarize_peel_census sites =
  let localized = List.count sites ~f:(fun (_, s) -> is_localized_peel s) in
  let ceded =
    List.count sites ~f:(fun (_, s) -> match s with Peel_ceded _ -> true | _ -> false)
  in
  { sites; localized; ceded; declined = List.length sites - localized - ceded }

(** How the accumulator of one reduction level is held — decided ONCE, and consumed by every
    rendering of that level (gh-ocannl-754). A [Workgroup_reduce] level renders as the warp-shuffle
    tree, a [Vectorized] level as the SIMD accumulator grid, and every kind falls back through the
    localizing serial form; each of the three holds the accumulator somewhere other than its storage
    cell, and until this decision existed each recognized the accumulation through an analysis of
    its own — the shuffle and the grid through a single-statement recognizer, the serial form
    through {!Low_level.peel_accum_nest} plus the storage-pinning carve-out. Wherever the two
    disagreed on a body, a retype changed the accumulation WIDTH and so the value (gh-ocannl-639 on
    [Unrolled], gh-ocannl-682 on RNG-bearing shuffles). Now the peel and the carve-out are asked
    here, once, and a rendering that holds the accumulator wide may do so exactly where the serial
    form localizes. *)
type accum_width =
  | Accum_not_a_nest of Low_level.peel_refusal
      (** {!Low_level.peel_accum_nest} reached no accumulation base under the level. *)
  | Accum_base of {
      tn : Tnode.t;
      idcs : Indexing.axis_index array;
      base : [ `Update of Low_level.scalar_t | `Scope of Low_level.scope_id * Low_level.t list ];
      debug : string;
      rebuild : Low_level.t -> Low_level.t;
      verdict : peel_verdict;
          (** What the peel decided, the level being rendered counted in ([levels >= 1]). *)
      pinned : peel_skip option;
          (** [Some why]: the serial rendering keeps the accumulator in its storage cell, narrowing
              every step, so no rendering may hold it wider. [None]: the serial rendering localizes
              it at the residency, and so may any other. *)
    }

type statement_accum = {
  sa_tn : Tnode.t;
  sa_idcs : Indexing.axis_index array;
  sa_op : Ops.binop;
  sa_contrib : Low_level.scalar_t;
  sa_verdict : peel_verdict;
  sa_pinned : peel_skip option;
}
(** The base of an {!accum_width} that is a single accumulation STATEMENT at the level itself —
    [acc[idcs] = op(acc[idcs], contrib)] or its FMA form, no level or guard between — which is the
    shape the warp-shuffle and SIMD renderings can render. *)

(** The one-line peel census a report prints beside a routine (gh-ocannl-733): how many reduction
    sites localized, and the distinct verdicts they earned. *)
let peel_summary_string summary =
  match summary.sites with
  | [] -> "no reduction peel site"
  | sites ->
      let counted =
        List.map
          (List.dedup_and_sort (List.map sites ~f:snd) ~compare:compare_peel_site)
          ~f:(fun s ->
            Printf.sprintf "%s x%d"
              (Sexp.to_string (sexp_of_peel_site s))
              (List.count sites ~f:(fun (_, s') -> equal_peel_site s s')))
      in
      Printf.sprintf "%d localized, %d ceded, %d declined: %s" summary.localized summary.ceded
        summary.declined (String.concat ~sep:", " counted)

(* {2 The per-level rendering census (gh-ocannl-724)}

   Which codegen arm actually rendered each [For_loop] level and each emitted memory store. Paired
   with {!peel_census} (which records what the peel decided) and {!mma_census} (which records how
   [Tile_mma] statements rendered), this lets [reduction_forms] check codegen's own per-level report
   directly — including kernels that combine two arms, such as a localized peel around an inner SIMD
   reduction — and retire its textual classifier over emitted source files. *)

(* Re-exported with its constructors only to derive [variants] here, where the .mli hides the
   constructor values and [is_] predicates it generates; derived in [C_syntax_intf], which has no
   .mli, they would all be exports nobody reads. The compiler checks this equation against the
   definition. *)
type loop_rendering = C_syntax_intf.loop_rendering =
  | Render_serial
  | Render_vectorize_pragma
  | Render_localized_peel
  | Render_unrolled of { copies : int }
  | Render_simd_reduce of { target : [ `Cell | `Local ]; lanes : int; chains : int }
  | Render_simd_elementwise of { lanes : int }
  | Render_warp_shuffle of { warps : int }
  | Render_lane_all_reduce of { warps : int }
  | Render_hardware_binding of [ `Grid | `Workgroup ]
  | Render_parallel_grid of { chunks : int }
[@@deriving variants]

let loop_rendering_constructors = List.map Variants_of_loop_rendering.descriptions ~f:fst
let loop_rendering_name = Variants_of_loop_rendering.to_name
let render_census_enabled () = (census_cells ()).render_enabled
let render_loop_census () = (census_cells ()).render_loops
let render_store_census () = (census_cells ()).render_stores

let render_summary_string (summary : render_summary) =
  match summary.loops with
  | [] -> Printf.sprintf "no loops, %d store(s)" (List.length summary.stores)
  | loops ->
      let loop_desc e =
        Printf.sprintf "%s%s->%s"
          (if e.in_peel_scope then "peel:" else "")
          (Sexp.to_string (Low_level.sexp_of_axis_type e.axis))
          (Sexp.to_string (sexp_of_loop_rendering e.rendering))
      in
      Printf.sprintf "%d loop(s) [%s], %d store(s)" (List.length loops)
        (String.concat ~sep:", " (List.map loops ~f:loop_desc))
        (List.length summary.stores)

(* {2 The volatility census (gh-ocannl-782, gh-ocannl-820)}

   Which serial accumulations in a routine carry the {!C_syntax_config.volatile_serial_accumulation}
   workaround, in which of its two forms, and which were left alone. The emitted text answers "does
   this expression contain a volatile read"; it does not answer "how many accumulations did this
   routine have, and did any of them escape the workaround" — and that second question is the one a
   residency or performance investigation asks.

   Collected where each decision is made (the [Local_scope]/[Declare_local] declarations and their
   rendered [Set_local] reads for the localized form, [pp_ll]'s [Set] case for the read-modify-write
   form). The two arms are censused asymmetrically, and deliberately. A reduction-shaped scope local
   is recorded on EVERY backend — the classification it needs is computed anyway, so a routine
   compiled for a C backend still reports "three accumulations, none protected" — while the
   device-memory RMW is recorded only where the backend requests the workaround, because elsewhere
   its structural predicate is never evaluated (the capability short-circuits it) and there is no
   decision to record. {!field-volatility_summary.requested} is what tells the two situations
   apart. *)

let volatility_census_enabled () = (census_cells ()).volatility_enabled
let volatility_census () = (census_cells ()).volatility

(* Set by the backend functor at each [compile_proc], read by the summary: the capability is a
   per-backend source constant, and a summary that did not carry it could not tell "this backend
   leaves accumulators alone" from "this routine had none". *)
let volatility_requested () = (census_cells ()).volatility_requested

let summarize_volatility_census ~requested entries =
  let count f = List.count entries ~f:(fun (_, s) -> f s) in
  {
    entries;
    requested;
    volatile_accumulations = count (function Volatile_accumulation_reads _ -> true | _ -> false);
    plain_accumulations = count (function Plain_accumulator _ -> true | _ -> false);
    volatile_rmw_reads = count (function Volatile_rmw_reads _ -> true | _ -> false);
  }

(** The one-line volatility census a report prints beside a routine (gh-ocannl-782/820): how many
    serial accumulations this routine carries and how many selected the volatile-read workaround. *)
let volatility_summary_string summary =
  let accumulations = summary.volatile_accumulations + summary.plain_accumulations in
  if not summary.requested then
    Printf.sprintf "%d accumulation(s), workaround not requested by this backend" accumulations
  else
    Printf.sprintf
      "%d of %d accumulation(s) use the volatile-read workaround, %d volatile rmw read(s)"
      summary.volatile_accumulations accumulations summary.volatile_rmw_reads

(* {2 The Grid census (gh-ocannl-1668)}

   Whether each outermost [Grid] loop of a pool-backed CPU compile actually rendered on the pool,
   and if not, which rule kept it serial. The serial loop is correct, so a decline is invisible in
   the values and, unless [schedule_log_declines] is on, everywhere else: [narrow_gebp_bench]'s
   [packmma_par] at n = 512 ran serially for want of the per-chunk privatization cap and was timed,
   slower than its serial twin, under a parallel label (lukstafi/ocannl-staging#1457). Collected
   where the decision is made ([collect_parallel_grid]). *)

let grid_census_enabled () = (census_cells ()).grid_enabled
let grid_census () = (census_cells ()).grid

(* Set by [collect_parallel_grid] when its pool gate passes, read by the summary, for the reason
   {!volatility_requested} is: a summary without it could not tell "no pool" from "no Grid loop". *)
let grid_pool_available () = (census_cells ()).grid_pool_available

let summarize_grid_census ~pool loops =
  let pool_rendered =
    List.count loops ~f:(fun e -> match e.site with Grid_pool _ -> true | Grid_serial _ -> false)
  in
  { loops; pool; pool_rendered; serial = List.length loops - pool_rendered }

(** The sentence a decline diagnostic and the census line say for a serial reason. *)
let grid_serial_reason_string = function
  | Grid_opaque_body -> "opaque statement or barrier under the loop body"
  | Grid_scope_local_escapes ->
      "a scope local is set under the loop but declared outside it (function-scope storage would \
       race across chunks)"
  | Grid_local_accessed_outside local ->
      Printf.sprintf
        "local %s is written grid-variantly (fails the shared rule) and is also accessed outside \
         the loop body (fails the privatization rule)"
        local
  | Grid_local_not_covering local ->
      Printf.sprintf
        "local %s fails the shared rule, and its first access per iteration is not a standalone \
         covering write (fails the privatization rule)"
        local
  | Grid_private_over_cap { private_bytes; cap } ->
      Printf.sprintf
        "its privatized tiles take %d bytes per chunk, over cc_grid_private_bytes_cap = %d"
        private_bytes cap
  | Grid_below_min_updates { updates; floor } ->
      Printf.sprintf
        "native fork/join has only %d estimated scalar updates per launch, below \
         cc_grid_min_updates = %d"
        updates floor
  | Grid_offset_range { from_; to_ } ->
      Printf.sprintf "its range %d..%d does not start at 0" from_ to_

(** The one-line Grid census a report prints beside a routine (gh-ocannl-1668): how many outermost
    [Grid] loops rendered on the pool, and why each of the others is serial. *)
let grid_summary_string summary =
  if not summary.pool then "grid: no pool-parallel rendering"
  else
    match summary.loops with
    | [] -> "grid: no Grid loop"
    | loops ->
        let serial =
          List.filter_map loops ~f:(fun e ->
              match e.site with
              | Grid_pool _ -> None
              | Grid_serial why ->
                  Some (Printf.sprintf "%s serial: %s" e.loop (grid_serial_reason_string why)))
        in
        Printf.sprintf "grid: %d of %d on the pool%s" summary.pool_rendered (List.length loops)
          (if List.is_empty serial then "" else "; " ^ String.concat ~sep:"; " serial)

(* Shared save/clear/additive-restore bracket over one or more censuses in [census_cells]. Nesting
   on one domain is additive so an enclosing bracket still observes inner compiles — except
   [volatility_requested], which keeps the enclosing compile's backend capability — while another
   domain's brackets stay isolated. *)
let bracket_list ~saved_enabled cell =
  let saved = !cell in
  cell := [];
  fun () -> cell := if saved_enabled then !cell @ saved else saved

let enter_flag cell ~clear ~restore =
  let saved = !cell in
  cell := clear;
  fun () -> cell := restore ~saved ~inner:!cell

let enter_mma c =
  let saved_enabled = !(c.mma_enabled) in
  c.mma_enabled := true;
  let r_mma = bracket_list ~saved_enabled c.mma
  and r_scopes = bracket_list ~saved_enabled c.mma_scopes
  and r_emitted = bracket_list ~saved_enabled c.mma_emitted in
  fun () ->
    c.mma_enabled := saved_enabled;
    r_mma ();
    r_scopes ();
    r_emitted ()

let enter_peel c =
  let saved_enabled = !(c.peel_enabled) in
  c.peel_enabled := true;
  let r_peel = bracket_list ~saved_enabled c.peel in
  fun () ->
    c.peel_enabled := saved_enabled;
    r_peel ()

let enter_render c =
  let saved_enabled = !(c.render_enabled) in
  c.render_enabled := true;
  let r_loops = bracket_list ~saved_enabled c.render_loops
  and r_stores = bracket_list ~saved_enabled c.render_stores in
  fun () ->
    c.render_enabled := saved_enabled;
    r_loops ();
    r_stores ()

let enter_volatility c =
  let saved_enabled = !(c.volatility_enabled) in
  c.volatility_enabled := true;
  let r_vol = bracket_list ~saved_enabled c.volatility
  and r_req =
    enter_flag c.volatility_requested ~clear:false ~restore:(fun ~saved ~inner:_ -> saved)
  in
  fun () ->
    c.volatility_enabled := saved_enabled;
    r_vol ();
    r_req ()

let enter_grid c =
  let saved_enabled = !(c.grid_enabled) in
  c.grid_enabled := true;
  let r_grid = bracket_list ~saved_enabled c.grid
  and r_pool =
    enter_flag c.grid_pool_available ~clear:false ~restore:(fun ~saved ~inner ->
        if saved_enabled then saved || inner else saved)
  in
  fun () ->
    c.grid_enabled := saved_enabled;
    r_grid ();
    r_pool ()

let summarize_mma_cells c =
  summarize_census ~fragment_scopes:(List.length !(c.mma_scopes))
    ~emitted_formats:(List.rev !(c.mma_emitted)) (List.rev !(c.mma))

let summarize_peel_cells c = summarize_peel_census (List.rev !(c.peel))

let summarize_render_cells c =
  { loops = List.rev !(c.render_loops); stores = List.rev !(c.render_stores) }

let summarize_volatility_cells c =
  summarize_volatility_census ~requested:!(c.volatility_requested) (List.rev !(c.volatility))

let summarize_grid_cells c =
  summarize_grid_census ~pool:!(c.grid_pool_available) (List.rev !(c.grid))

let with_bracket ~enter ~summarize f =
  let restore = enter () in
  Exn.protect
    ~f:(fun () ->
      let result = f () in
      (result, summarize ()))
    ~finally:restore

(** Run [f] with all five codegen censuses collecting on this domain, and return its result
    alongside the combined {!compile_census}. All cells are saved and restored (including when [f]
    raises). *)
let with_compile_census f =
  let c = census_cells () in
  with_bracket
    ~enter:(fun () ->
      let r_mma = enter_mma c
      and r_peel = enter_peel c
      and r_render = enter_render c
      and r_vol = enter_volatility c
      and r_grid = enter_grid c in
      fun () ->
        r_mma ();
        r_peel ();
        r_render ();
        r_vol ();
        r_grid ())
    ~summarize:(fun () ->
      {
        mma = summarize_mma_cells c;
        peel = summarize_peel_cells c;
        render = summarize_render_cells c;
        volatility = summarize_volatility_cells c;
        grid = summarize_grid_cells c;
      })
    f

let with_census f =
  let c = census_cells () in
  with_bracket ~enter:(fun () -> enter_mma c) ~summarize:(fun () -> summarize_mma_cells c) f

let with_peel_census f =
  let c = census_cells () in
  with_bracket ~enter:(fun () -> enter_peel c) ~summarize:(fun () -> summarize_peel_cells c) f

let with_render_census f =
  let c = census_cells () in
  with_bracket ~enter:(fun () -> enter_render c) ~summarize:(fun () -> summarize_render_cells c) f

let with_volatility_census f =
  let c = census_cells () in
  with_bracket
    ~enter:(fun () -> enter_volatility c)
    ~summarize:(fun () -> summarize_volatility_cells c)
    f

(* The names a blend binds its arms to, in its own block, so an inner blend shadows an outer one's
   and no arm can mention them. *)
let blend_local_a = "ocannl_sel_a__"

(** The two [Blend_over_locals] renderings, shared by [C_syntax.pp_scalar_op] and
    {!operand_conditionality_violations} so the checked text is the emitted one: an
    immediately-invoked lambda capturing by reference ([[&]() { ... }()]) that binds the arms to
    [decl] locals, in order, then returns the dialect's own short-circuiting spelling over the
    names. A [Where] binds both arms, a gate ([Relu_gate], [Satur01_gate]) its gated operand -- its
    other arm is the spelling's own constant. The first binding's declaration shares the opening
    line, as cc's blend does, so a reader of the emitted text finds a blend's block by its opening
    line. *)
module Over_locals : sig
  val blend_where :
    wrap:blend_wrapper ->
    decl:string ->
    ternop_syntax:
      (Ops.prec ->
      Ops.ternop ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document) ->
    Ops.prec ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document

  val blend_gate :
    wrap:blend_wrapper ->
    decl:string ->
    binop_syntax:(Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document) ->
    Ops.prec ->
    Ops.binop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document
end = struct
  let blend_local_b = "ocannl_sel_b__"

  let wrap ~wrap ~decl bindings body =
    let open PPrint in
    let binding (name, value) =
      string decl ^^ space ^^ string name ^^ string " =" ^^ nest 2 (break 1 ^^ value) ^^ string ";"
    in
    let open_tok, ret_tok, close_tok =
      match wrap with
      | `Stmt_expr -> ("({ ", "", "; })")
      | `Lambda -> ("[&]() { ", "return ", "; }()")
    in
    group
      (string open_tok
      ^^ separate (break 1) (List.map bindings ~f:binding)
      ^^ break 1 ^^ string ret_tok ^^ body ^^ string close_tok)

  let blend_where ~wrap:wrapper ~decl ~ternop_syntax prec cond a b =
    let open PPrint in
    wrap ~wrap:wrapper ~decl
      [ (blend_local_a, a); (blend_local_b, b) ]
      (ternop_syntax prec Ops.Where cond (string blend_local_a) (string blend_local_b))

  let blend_gate ~wrap:wrapper ~decl ~binop_syntax prec op cond v =
    wrap ~wrap:wrapper ~decl
      [ (blend_local_a, v) ]
      (binop_syntax prec op cond (PPrint.string blend_local_a))
end

(* Whether a backend stages through hardware workgroups: it declares workgroup-shared memory and has
   a barrier. Without either, workgroup-shared staging and explicit barriers lower to serial,
   loop-fissioned C (gh-ocannl-678), and no collective stages partials in shared memory -- the
   renderer and the workgroup-memory estimates of {!codegen_capabilities} ask this one question. *)
let has_workgroup_staging (module Config : C_syntax_config) =
  Option.is_some Config.shared_decl_prefix && Option.is_some Config.barrier_syntax

let legality_facts (module Config : C_syntax_config) : Backend_intf.legality_facts =
  let binds kind =
    let s0 = Option.is_some (Config.hardware_index ~kind ~slot:0) in
    (* Every C_syntax_config binds slots 0..2 uniformly; assert so [binds_grid] / [binds_workgroup]
       cannot drift from [bound_register]. *)
    assert (
      Bool.equal s0 (Option.is_some (Config.hardware_index ~kind ~slot:1))
      && Bool.equal s0 (Option.is_some (Config.hardware_index ~kind ~slot:2)));
    s0
  in
  let binds_grid = binds `Grid in
  let binds_workgroup = binds `Workgroup in
  {
    Backend_intf.binds_grid;
    binds_workgroup;
    fork_join_default = not binds_grid;
    warp_size = Config.warp_size;
    has_workgroup_staging = has_workgroup_staging (module Config);
    accum_prec = Config.accum_prec;
  }

let codegen_capabilities (module Config : C_syntax_config) =
  {
    Backend_intf.supports_f64 = Config.supports_f64;
    compute_prec = Config.compute_prec;
    accum_prec = Config.accum_prec;
    asynchronous_staging_copy = Option.is_some Config.async_copy;
    compiler_contraction_off = Config.compiler_contraction_off;
    mma_arm = Config.mma_arm;
    mma_operand_loads = Config.mma_operand_loads;
    (* gh-ocannl-1254: the hook itself, asked with no addresses — it decides acceptance from
       extents, spaces, layouts and strides alone, and the emission it returns is never applied
       here. *)
    mma_accepts =
      (fun ~d_prec
        ~a_prec
        ~b_prec
        ~ta
        ~tb
        ~m
        ~n
        ~k
        ~fragment_target
        ~d:(ldd, (d_space, d_layout))
        ~a:(lda, (a_space, a_layout))
        ~b:(ldb, (b_space, b_layout))
      ->
        let a_src : mma_source = (lda, (a_space :> mma_space), a_layout)
        and b_src : mma_source = (ldb, (b_space :> mma_space), b_layout) in
        let statement (d : mma_operand) =
          match Config.mma_syntax with
          | None -> false
          | Some emit ->
              Option.is_some (emit ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k ~d ~a:a_src ~b:b_src)
        in
        (* Routine logging renders every [Tile_mma] through its scalar fallback, before any hook. *)
        (not (Utils.debug_log_from_routines ()))
        &&
        match fragment_target with
        | None -> statement (PPrint.empty, ldd, (d_space :> mma_space), d_layout)
        | Some (t_ld, (t_space, t_layout)) ->
            (* The renderer's order: the enclosing scope accepts the backing target and operands,
               then renders the update-only statement against its fragment array. *)
            let fragment_name = "__mma_probe" in
            (match Config.mma_fragment_syntax with
              | None -> false
              | Some scope ->
                  Option.is_some
                    (scope ~d_prec ~a_prec ~b_prec ~m ~n ~k ~fragment:fragment_name
                       ~target:(PPrint.empty, t_ld, (t_space :> mma_space), t_layout)
                       ~a:a_src ~b:b_src
                       ~body:(fun () -> PPrint.empty)))
            && statement (PPrint.empty, ldd, `Fragment fragment_name, d_layout));
    mma_operand_fragments = Config.mma_operand_fragments;
    mma_kernel_workgroup_bytes = Config.mma_kernel_workgroup_bytes;
    workgroup_allocation_alignment = Config.workgroup_allocation_alignment;
    workgroup_start_alignment = Config.workgroup_start_alignment;
    workgroup_reporting_granule = Config.workgroup_reporting_granule;
    (* gh-ocannl-1168: [extent / warp_size] slots where the lane all-reduce spans several whole
       simdgroups -- a shuffle-capable backend with barriers and shared declarations, an f32/f64
       residency (the precisions [ocannl_shfl_xor] is overloaded at), routine logging off -- and
       none otherwise (one simdgroup needs no partials; anything else renders serially). The
       renderer ([try_lane_all_reduce]) decides by this very field, so the estimate cannot drift
       from the kernel; the structural half is [Low_level.lane_all_reduce_sites]. *)
    lane_all_reduce_workgroup_bytes =
      (fun ~extent ~prec ->
        let warp = Config.warp_size in
        match prec with
        | (Ops.Single_prec _ | Ops.Double_prec _)
          when warp > 1 && extent > warp
               && extent % warp = 0
               && has_workgroup_staging (module Config)
               && not (Utils.debug_log_from_routines ()) ->
            extent / warp * Ops.prec_in_bytes prec
        | _ -> 0);
    (* gh-ocannl-1452: [extent / warp_size] slots of the residency precision where the warp-shuffle
       reduction into a cell spans several whole warps and its multi-warp form renders -- a
       power-of-two count of at most [warp_size] warps (the identity-free second phase), barriers
       and shared declarations, an f32/f64 residency -- and none otherwise (one warp needs no
       partials; the renderer refuses everything else). [try_warp_reduce] checks its declaration
       against this very field; the structural half is [Low_level.warp_reduce_cell_sites]. *)
    warp_reduce_workgroup_bytes =
      (fun ~extent ~prec ->
        let warp = Config.warp_size in
        match prec with
        | (Ops.Single_prec _ | Ops.Double_prec _)
          when warp > 1 && extent > warp
               && extent % warp = 0
               && Int.is_pow2 (extent / warp)
               && extent / warp <= warp
               && has_workgroup_staging (module Config) ->
            extent / warp * Ops.prec_in_bytes prec
        | _ -> 0);
    select_blend =
      (fun prec ->
        match Config.select_blend_syntax prec with
        | None -> None
        | Some (Blend_truth _) -> Some `Blend_truth
        | Some (Blend_over_locals _) -> Some `Blend_over_locals);
    legality_facts = Some (legality_facts (module Config));
  }

(** Whether [c] lies exactly halfway between two adjacent f32 values, so that narrowing it to f32 is
    a tie that IEEE-754 breaks to even -- and any decimal near but not equal to [c] would instead
    break by whichever side it fell on.

    Computed against the two neighbours rather than by masking mantissa bits, so that the f32
    subnormal range (where the retained-bit count shrinks, and a bit mask would need a second case)
    is covered by the same three lines. Values that overflow f32 have no neighbours to sit between
    and are not ties. *)
let is_f32_tie c =
  Float.is_finite c
  && (Float.(abs c = 0x1.ffffffp+127)
     (* The OVERFLOW midpoint, which the neighbour walk below cannot see: halfway between the
        largest finite f32 and the (unrepresentable) 2^128 that would follow it. IEEE-754 rounds it
        to even, and the even candidate is the one that overflows, so the host answers an infinity
        while a decimal spelling of it -- necessarily just under the midpoint, since the midpoint's
        exact decimal is longer -- answers the largest finite f32. The tie has exactly one
        magnitude, so naming it is complete rather than a first case of many. *)
     ||
     let f = Int32.float_of_bits (Int32.bits_of_float c) in
     Float.is_finite f
     && Float.(f <> c)
     &&
     let bits = Int32.bits_of_float f in
     (* One f32 step from [f] towards [c]: away from zero when they share a direction, towards it
        otherwise, since the bit pattern's order tracks magnitude rather than value. *)
     let step =
       if Float.(c > f) then if Float.(f >= 0.) then Int32.(bits + one) else Int32.(bits - one)
       else if Float.(f > 0.) then Int32.(bits - one)
       else Int32.(bits + one)
     in
     let g = Int32.float_of_bits step in
     Float.is_finite g && Float.(abs (c - f) = abs (g - c)))

(** A C source literal for the floating-point constant [c], as a {e double}-typed floating literal
    that parses back to exactly [c] on every C-family backend.

    Three properties, each of which [%.16g] alone gets wrong (gh-ocannl-623). Two of them are not
    C's alone — a debug dump wants a floating literal that round-trips for the same reasons a kernel
    does — so they live in {!Utils.decimal_float_literal}, which the IR printers share
    (gh-ocannl-713):

    - {b It is a floating literal, not an integer one.} In C the consequence is direct: [2.] came
      out as the integer literal [2], value-preserving in the cast contexts the constants happen to
      sit in today — but [-0.] came out as ["-0"], the integer zero, hence [+0.0] once cast, so a
      [-0.0] in host data silently reached kernels as [+0.0] wherever the constant fill inlines as
      scalar stores (gh-ocannl-615 fixed that one value). The rest of the class is latent rather
      than inert: an integer literal divides as an integer against another one, promotes as an
      integer, and would overflow its type once the digits outgrow [long long].
    - {b It round-trips.} That reaches emitted code for real: hosted constant inits (gh-ocannl-633)
      inline arbitrary host values as scalar stores, and [0.1 +. 0.2] at 16 digits is a
      {e different} double. Values that already round-trip at 16 digits keep their exact previous
      spelling, which is why no codegen golden moves except by the appended [.0].
    - {b The specials are spelled, not printed.} This one is C's own, and is why the shared
      rendering is called only after they are ruled out: it leaves them as [%.16g]'s words ([inf],
      [nan]), which no C dialect parses. [INFINITY] and [NAN] are C99 [math.h] macros that MSL also
      provides; the CUDA and HIP preludes define them under [#ifndef] since nvrtc/hiprtc supply no
      standard headers. [(-INFINITY)] is parenthesized so it cannot glue into [--INFINITY] beside a
      subtraction. A NaN's payload and sign do not survive this (no dialect spells a payload
      portably); nothing in OCANNL depends on them, and a bit-exact constant has
      {!Low_level.Constant_bits} available.

    Deliberately {e not} carried here: a precision suffix. The literal is always double-typed and
    the narrowing is [B.convert_precision]'s cast, which is a single rounding of the exact host
    double — the same conversion the host performs when it stores the value. An [f]-suffixed decimal
    would instead round the decimal straight to float. The cast is present for every non-double
    target: [Ops.c_convert_precision] and each backend's override return [("", "")] only when [from]
    and [to_] are the same precision.

    That last argument has a hole, and {!is_f32_tie} is what fills it: the cast only {e is} a
    narrowing where the dialect has a [double]. MSL does not, so Metal rounds the decimal itself, at
    parse time, to f32. A decimal that round-trips as a double is not thereby exact, so the two
    readings — round [c] to f32, versus round a decimal near [c] to f32 — can differ, and they
    differ exactly when [c] sits on an f32 tie: the host takes ties-to-even while the dialect
    follows whichever side the decimal happens to land on. Which digit count is emitted then decides
    the value, so this is not a hazard the retry above introduced but one it {e moves}. A
    hexadecimal literal takes it away instead of moving it: it is exact by construction, so there is
    no parse-time rounding for either reading to disagree about, and both round [c] itself. It is
    spelled only for ties — a handful of values that were otherwise a coin toss — so the ordinary
    constant keeps its readable decimal, and C99, CUDA, HIP and MSL all accept the form.

    Integer targets on Metal bypass that f32 parse through [C_syntax_config.constant_literal]: its
    override truncates on the host and spells the in-range integer result directly. The default hook
    keeps this floating spelling for the other dialects. *)
let c_float_literal c =
  if Float.(c = infinity) then "INFINITY"
  else if Float.(c = neg_infinity) then "(-INFINITY)"
  else if Float.is_nan c then "NAN"
  else if is_f32_tie c then Printf.sprintf "%h" c
  else Utils.decimal_float_literal c

(** The C-family rendering of a binary operation, from {!Ops.binop_c_syntax}: prefix, first operand,
    infix, second operand (breaking after the operator), suffix.

    Outside {!Pure_C_config} because the GPU backends, which shadow [binop_syntax] wholesale (most
    ops need target-specific intrinsics or precision bridging), delegate here for the ops that are
    spelled the same in C, CUDA, HIP and MSL -- the comparisons and the logical connectives. Those
    then have one spelling ({!Ops.binop_c_syntax}) and one layout (here) across all backends,
    instead of a copy per backend. *)
let default_binop_syntax prec op v1 v2 =
  let op_prefix, op_infix, op_suffix = Ops.binop_c_syntax prec op in
  let open PPrint in
  group
    (string op_prefix ^^ v1 ^^ string op_infix
    ^^ ifflat (space ^^ v2) (nest 2 (break 1 ^^ v2))
    ^^ string op_suffix)

(** The RNG binops -- the two Threefry variants and the per-lane uniform conversion -- rendered as a
    call to the builtin of that name. Every C-family backend provides the same three builtins
    ([builtins.c], {!Builtins_cuda}, {!Builtins_metal}) under the same precision contract: the
    Threefry ops produce a uint4x32 block, and the lane conversion consumes one to produce the
    target precision, so it is the one binop that rejects uint4x32 (its builtin already yields the
    target precision, bypassing the generic bfloat16/fp8 compute-in-single wrapping).

    Backends pass their own two-argument [call] renderer -- the layouts differ in where a line break
    may fall -- and the [backend] name for the diagnostics. [op] must be one of the three ops above.
*)
let rng_binop_syntax ~backend ~call prec op =
  let uint4x32_only ~op_name ~builtin =
    match prec with
    | Ops.Uint4x32_prec _ -> call builtin
    | _ ->
        raise
        @@ Utils.User_error
             (Printf.sprintf "%s backend: %s requires target precision to be uint4x32, but got %s"
                backend op_name (Ops.prec_string prec))
  in
  match op with
  | Ops.Threefry4x32_crypto ->
      uint4x32_only ~op_name:"Threefry4x32_crypto" ~builtin:"arrayjit_threefry4x32_crypto"
  | Ops.Threefry4x32_light ->
      uint4x32_only ~op_name:"Threefry4x32_light" ~builtin:"arrayjit_threefry4x32_light"
  | Ops.Uint4x32_to_prec_uniform_lane -> (
      match prec with
      | Ops.Uint4x32_prec _ ->
          raise
          @@ Utils.User_error
               (Printf.sprintf
                  "%s backend: Uint4x32_to_prec_uniform_lane not supported for Uint4x32 target \
                   precision"
                  backend)
      | _ -> call ("uint4x32_to_" ^ Ops.prec_string prec ^ "_uniform_lane"))
  | _ -> invalid_arg "C_syntax.rng_binop_syntax: not a random number generation operator"

(** All maximal identifier-like substrings of [s] -- a run of alphanumerics and underscores starting
    at a letter or underscore. The [Satur01_gate] prefix
    ["__extension__ ({ __auto_type ocannl_sat01_x__ = ("] yields
    [["__extension__"; "__auto_type"; "ocannl_sat01_x__"]].

    A run whose first character is preceded by a digit or a [.] is the tail of a numeric literal
    ([f] in ["0.0f"], [h] in ["1.0h"]), not a name, and is skipped -- otherwise every single-letter
    literal suffix a backend emits would be reserved. *)
let extract_idents s =
  let n = String.length s in
  let result = ref [] in
  let i = ref 0 in
  while !i < n do
    if Char.is_alpha s.[!i] || Char.equal s.[!i] '_' then begin
      let j = ref !i in
      while !j < n && (Char.is_alphanum s.[!j] || Char.equal s.[!j] '_') do
        Int.incr j
      done;
      let literal_suffix = !i > 0 && (Char.is_digit s.[!i - 1] || Char.equal s.[!i - 1] '.') in
      if not literal_suffix then result := String.sub s ~pos:!i ~len:(!j - !i) :: !result;
      i := !j
    end
    else Int.incr i
  done;
  !result

(** Compatibility alias for the Ops-owned storage-bearing precision enumeration. Includes packed RNG
    state, excludes void; both renderer sweeps share {!Ops.storage_precs}. *)
let all_precs = Ops.storage_precs

(** [dialect_probe f] asks a backend's syntax hook whether it supports a (precision, operator),
    conversion or vector-type pair: [Some (f ())], or [None] where the hook refuses the pair. A
    refusal is [Invalid_argument] or [Utils.User_error], the two exceptions every dialect raises for
    an unsupported pair, while selecting a rendering or while applying it. Any other exception is a
    bug in the hook and propagates: a probe that read it as "unsupported" would turn the bug into a
    silently dropped reserved identifier or a declined packed path. *)
let dialect_probe f =
  match f () with v -> Some v | exception (Invalid_argument _ | Utils.User_error _) -> None

(** Every function and type name a backend's operator rendering can emit, obtained by rendering each
    (precision, operator) pair over a placeholder operand and harvesting the identifiers.

    Rendering the syntax functions is what makes this correct per backend: reading the names off
    {!Ops.unop_c_syntax} instead would describe *C*, and the GPU backends shadow those functions
    wholesale. MSL spells [Tanh_approx] as [tanh] where C spells it [tanhf], so the C-derived list
    left ["tanh"] free for a tensor node -- and {!Tensor.unop}'s [~op_label] makes that an ordinary
    name, minted by every [Operation.tanh]. The Metal kernel then declared
    [device float *__restrict tanh] and the call on the next line resolved to that pointer
    (gh-ocannl-553). The same holds for [exp], [log], [sqrt], [sin], [cos], [trunc]: unsuffixed in
    MSL, suffixed in C.

    A (precision, operator) or conversion pair the backend refuses ({!dialect_probe}), either while
    selecting the renderer or while applying it, contributes no names; any other exception
    propagates, so a renderer bug cannot silently drop reserved identifiers from [ident_blacklist].
*)
let op_syntax_idents ~ternop_syntax ~binop_syntax ~unop_syntax ~vec_unop_syntax ~convert_precision =
  let names = ref (Set.empty (module String)) in
  let add_string s = List.iter (extract_idents s) ~f:(fun name -> names := Set.add !names name) in
  let arg = PPrint.string "?" in
  let add_doc f =
    match dialect_probe f with
    | None -> ()
    | Some doc ->
        let buf = Buffer.create 256 in
        (* A width no rendering reaches keeps identifiers off line boundaries. *)
        PPrint.ToBuffer.pretty 1.0 1_000_000 buf doc;
        add_string (Buffer.contents buf)
  in
  List.iter all_precs ~f:(fun prec ->
      List.iter Ops.all_of_ternop ~f:(fun op ->
          add_doc (fun () -> ternop_syntax prec op arg arg arg));
      List.iter Ops.all_of_binop ~f:(fun op -> add_doc (fun () -> binop_syntax prec op arg arg));
      List.iter Ops.all_of_unop ~f:(fun op -> add_doc (fun () -> unop_syntax prec op arg));
      List.iter Ops.all_of_vec_unop ~f:(fun op -> add_doc (fun () -> vec_unop_syntax prec op arg));
      List.iter all_precs ~f:(fun to_ ->
          match dialect_probe (fun () -> convert_precision ~from:prec ~to_) with
          | None -> ()
          | Some (prefix, suffix) ->
              add_string prefix;
              add_string suffix));
  Set.to_list !names

(** What a backend's operator renderings actually emit, checked against the operand-evaluation
    contract they are supposed to implement ({!Ops.binop_conditionality} /
    {!Ops.ternop_conditionality}) -- returns one message per disagreement, [[]] when they agree
    (gh-ocannl-582).

    The classifier is what {!Low_level.affine_accesses} and both {!Cost_model} walks consume, and
    the renderers are the ground truth it describes; checking rather than consulting is deliberate,
    since a renderer cannot ask "am I allowed to short-circuit here" -- it either emits a
    conditional or it does not. Each operator is rendered over distinguishable placeholder operands
    at every precision, and the emitted text is read for the only C-family constructs that can skip
    an operand: [?:], [&&] and [||]. The check counts first-operand tokens in the emitted expression
    only. It does not expand macros or inline helper bodies. So:

    - a projection ([Only_first] / [Only_second]) must not mention its discarded operand -- every
      backend rejects one outright, which satisfies this trivially, and {!C_syntax.pp_scalar} emits
      the selected operand alone before [binop_syntax] is ever reached;
    - [Both_operands] / [Gated_second] must render their first operand exactly once;
    - [Gated_second] must place one of those constructs before its second operand;
    - [Both_operands] / [All_three] must emit none of them anywhere -- an [Ops.Max] spelled
      [(a > b ? a : b)] would evaluate [a] twice and [b] conditionally, and the cost model's floor
      would keep charging both;
    - [Cond_and_one_arm] must put its arms on the two sides of a [?:] alternative, which is what
      rules out MSL's [select] (a call: it evaluates both arms, so a range guard lowered to [Where]
      would still perform its out-of-range read).

    The operator sweep is [Ops]' derived enumeration, so an operator added to {!Ops.binop} or
    {!Ops.ternop} is checked here without anyone remembering to list it. A (precision, operator)
    pair the backend refuses ({!dialect_probe}) contributes nothing. *)
let operand_conditionality_violations ~ternop_syntax ~binop_syntax ~select_blend_syntax =
  let violations = ref [] in
  let report what msg = violations := Printf.sprintf "%s: %s" what msg :: !violations in
  let a1 = PPrint.string "$1" and a2 = PPrint.string "$2" and a3 = PPrint.string "$3" in
  let render f =
    dialect_probe (fun () ->
        let buf = Buffer.create 256 in
        (* A width no rendering reaches keeps the placeholders off line boundaries. *)
        PPrint.ToBuffer.pretty 1.0 1_000_000 buf (f ());
        Buffer.contents buf)
  in
  let at s ph = String.substr_index s ~pattern:ph in
  let gated_in s =
    String.exists s ~f:(Char.equal '?')
    || String.is_substring s ~substring:"&&"
    || String.is_substring s ~substring:"||"
  in
  let gated_before s pos = gated_in (String.prefix s pos) in
  List.iter all_precs ~f:(fun prec ->
      let at_prec op_name = Printf.sprintf "%s at %s" op_name (Ops.prec_string prec) in
      List.iter Ops.all_of_binop ~f:(fun op ->
          match render (fun () -> binop_syntax prec op a1 a2) with
          | None -> ()
          | Some s -> (
              let what = at_prec (Ops.binop_cd_fallback_syntax op) in
              let i1 = at s "$1" and i2 = at s "$2" in
              match Ops.binop_conditionality op with
              | Ops.Only_first ->
                  if Option.is_some i2 then
                    report what
                      "classified as a projection onto the first operand, but the rendering \
                       mentions the second"
              | Ops.Only_second ->
                  if Option.is_some i1 then
                    report what
                      "classified as a projection onto the second operand, but the rendering \
                       mentions the first"
              | (Ops.Both_operands | Ops.Gated_second) as cond -> (
                  (if Option.is_none i1 then report what "the first operand is not rendered"
                   else
                     let uses =
                       List.length (String.substr_index_all s ~may_overlap:false ~pattern:"$1")
                     in
                     if uses <> 1 then
                       report what
                         (Printf.sprintf "first operand occurs %d times, expected one" uses));
                  match (cond, i2) with
                  | _, None -> report what "the second operand is not rendered"
                  | Ops.Gated_second, Some i2 ->
                      if not (gated_before s i2) then
                        report what
                          "classified as gating its second operand, but the rendering reaches it \
                           without a [?], [&&] or [||]"
                  | _, Some _ ->
                      if gated_in s then
                        report what
                          "classified as always evaluating both operands, but the rendering \
                           short-circuits ([?], [&&] or [||])")));
      List.iter Ops.all_of_ternop ~f:(fun op ->
          match render (fun () -> ternop_syntax prec op a1 a2 a3) with
          | None -> ()
          | Some s -> (
              let what = at_prec (Ops.ternop_cd_syntax op) in
              match (at s "$1", at s "$2", at s "$3") with
              | None, _, _ | _, None, _ | _, _, None -> report what "not every operand is rendered"
              | Some _, Some i2, Some i3 -> (
                  match Ops.ternop_conditionality op with
                  | Ops.All_three ->
                      if gated_in s then
                        report what
                          "classified as always evaluating all three operands, but the rendering \
                           short-circuits ([?], [&&] or [||])"
                  | Ops.Cond_and_one_arm ->
                      if not (gated_before s i2) then
                        report what
                          "classified as evaluating one arm, but the rendering reaches the first \
                           arm without a [?]";
                      if
                        i3 <= i2
                        || not
                             (String.is_substring
                                (String.sub s ~pos:i2 ~len:(i3 - i2))
                                ~substring:":")
                      then
                        report what
                          "classified as evaluating one arm, but its arms are not the two sides of \
                           a [?:] alternative -- a call form (MSL's [select]) evaluates both")));
      (* gh-ocannl-1622: the blend is the one rendering that must evaluate both arms
         unconditionally: each arm is rendered before any construct that could skip it. (The
         selection itself may be a [?:] -- over values already computed, it skips nothing.) *)
      let check_blend what f ~arms =
        match render f with
        | None -> ()
        | Some s -> (
            match (at s "$1", List.map arms ~f:(at s)) with
            | None, _ -> report what "not every operand is rendered"
            | Some _, positions when List.exists positions ~f:Option.is_none ->
                report what "not every operand is rendered"
            | Some _, positions ->
                let last =
                  List.fold positions ~init:0 ~f:(fun m p -> Int.max m (Option.value_exn p))
                in
                if gated_before s last then
                  report what
                    "must evaluate both arms unconditionally, but the rendering reaches an arm \
                     after a [?], [&&] or [||]")
      in
      match select_blend_syntax prec with
      | None -> ()
      | Some (Blend_truth blend) ->
          check_blend (at_prec "select blend") (fun () -> blend a1 a2 a3) ~arms:[ "$2"; "$3" ]
      | Some (Blend_over_locals { decl; wrap }) ->
          check_blend
            (at_prec "select blend over a where")
            (fun () -> Over_locals.blend_where ~wrap ~decl ~ternop_syntax prec a1 a2 a3)
            ~arms:[ "$2"; "$3" ];
          List.iter [ Ops.Relu_gate; Ops.Satur01_gate ] ~f:(fun op ->
              check_blend
                (at_prec ("select blend over " ^ Ops.binop_cd_fallback_syntax op))
                (fun () -> Over_locals.blend_gate ~wrap ~decl ~binop_syntax prec op a1 a2)
                ~arms:[ "$2" ]));
  List.rev !violations

(** The names defined by a backend's builtins table (the keys of its
    [(name, definition, dependencies)] entries), for its [ident_blacklist]. A node taking one of
    these names both shadows the definition and, since {!filter_and_prepend_builtins} selects
    entries by searching the rendered kernel for their key, drags the definition into a kernel that
    never calls it. *)
let builtin_idents builtins = List.map builtins ~f:(fun (key, _, _) -> key)

(** The definitions a use of [keys] needs from a [(name, definition, dependencies)] builtins table:
    the entries for [keys] and, recursively, their dependencies, in TABLE order -- which is the
    order the table's definitions rely on (a macro's guard names the macros above it). How
    {!C_syntax.filter_and_prepend_builtins} assembles a kernel's prelude, and how a probe outside
    the backend compiles a builtin the way a kernel does. *)
let builtin_definitions builtins ~keys =
  let rec add needed key =
    if Set.mem needed key then needed
    else
      let needed = Set.add needed key in
      match List.find builtins ~f:(fun (k, _, _) -> String.equal k key) with
      | Some (_, _, deps) -> List.fold deps ~init:needed ~f:add
      | None -> needed
  in
  let needed = List.fold keys ~init:(Set.empty (module String)) ~f:add in
  List.filter_map builtins ~f:(fun (key, definition, _) ->
      if Set.mem needed key then Some definition else None)

(** Builtin parameter guards (gh-ocannl-1768): a check that every builtin call a kernel makes passes
    each argument at a type the parameter holds without narrowing, enabled by the test seam
    {!Param_guards.with_guards}.

    A builtin's parameter type and the C type of the operand its call site passes were never
    compared: the call converts implicitly, and a conversion that changes the value rather than the
    representation is silent. That is how [half] reached [half_to_uint4x32] by VALUE on cc and Metal
    (gh-ocannl-1704: 1.5 became counter 1), while every test of the table fed it raw bits on both
    sides. Under the seam each function a kernel calls is shadowed, after every definition and
    before the kernel, by a function-like macro that passes each argument through a guard naming the
    parameter type read off the function's own definition. The guard is the C++ narrowing rule --
    the one MSL's own compiler applies to a braced initialization: floating to integer, integer to
    floating, a narrower floating type, or an integer type whose range does not hold the operand's
    all fail, while a type the parameter holds exactly (a promotion, a wider type) passes. In C it
    is a [_Static_assert] over [__typeof__] of the argument, which evaluates the argument once, and
    in the C++ dialects the braced initialization at the call site itself (preserving a literal's
    constant-expression exemption), plus a class-to-integer refusal for CUDA/HIP floating wrappers.
    The C guard remains type-based and has no constant exemption. A failing guard fails the kernel's
    compile, which is what [test/operations/op_table_compile] claims never happens to an in-domain
    arm.

    A definition the guard cannot read is left unguarded, with the reason {!parameter_types} gives:
    a macro (no parameter types), a template or an overload set (the compiler picks the parameter
    type per call), a definition with no function, or a parameter passed by pointer, reference or
    array. *)
module Param_guards : sig
  val parameter_types : key:string -> string -> (string list, string) Result.t
  (** The parameter types of the function [key] that a table entry's [definition] defines, read off
      its signature, or why there are none to guard: {!a_macro} and {!not_a_function} for an entry
      that is no function, another reason for a function the guard skips. *)

  val a_macro : string
  (** The reason given for a macro. *)

  val not_a_function : string
  (** The reason given for an entry that names [key] nowhere as a call or a definition: a type, a
      constant, a header. *)

  val prelude : param_guard_dialect -> string
  (** The helpers the guards of {!guard} expand to, emitted once before them. *)

  val guard : param_guard_dialect -> key:string -> string list -> string
  (** The macro shadowing [key], whose parameters have these types. *)

  val with_guards : ?guard:bool -> ?overrides:(string * string) list -> (unit -> 'a) -> 'a
  (** [with_guards ?guard ?overrides f] runs [f] with every kernel prelude of a backend that
      declares a {!param_guard_dialect} guarding the functions the kernel calls (unless [guard] is
      [false]), and with each [(key, definition)] of [overrides] replacing that key's definition in
      the backend's table -- how a test plants a defect, and shows both that it compiles unguarded
      and that the guards catch it. A test seam: kernels are never guarded outside it. An override
      naming a key the table lacks fails the prelude's assembly. *)

  val active : unit -> (bool * (string * string) list) option
  (** [Some (guard, overrides)] inside {!with_guards}, [None] outside it. *)

  val note_emitted : int -> unit

  val emitted : unit -> int
  (** How many guards the preludes assembled in this process carried: zero where no backend declares
      a dialect, which is how a test sees that its guards were never emitted. *)
end = struct
  let is_ident c = Char.is_alphanum c || Char.equal c '_'

  (* The definition with its comments blanked out, so neither a commented-out signature nor a
     parenthesis in prose is read. *)
  let strip_comments s =
    let b = Bytes.of_string s in
    let n = String.length s in
    let blank i = if not (Char.equal s.[i] '\n') then Bytes.set b i ' ' in
    let rec go i =
      if i + 1 >= n then ()
      else if Char.equal s.[i] '/' && Char.equal s.[i + 1] '*' then block i
      else if Char.equal s.[i] '/' && Char.equal s.[i + 1] '/' then line i
      else go (i + 1)
    and block i =
      if i >= n then ()
      else if i + 1 < n && Char.equal s.[i] '*' && Char.equal s.[i + 1] '/' then (
        blank i;
        blank (i + 1);
        go (i + 2))
      else (
        blank i;
        block (i + 1))
    and line i =
      if i >= n || Char.equal s.[i] '\n' then go i
      else (
        blank i;
        line (i + 1))
    in
    go 0;
    Bytes.to_string b

  let words s =
    String.split_on_chars s ~on:[ ' '; '\t'; '\n'; '\r' ]
    |> List.filter ~f:(fun w -> not (String.is_empty w))

  let normalize s = String.concat ~sep:" " (words s)

  (* The text of the line holding position [i], up to [i]. *)
  let line_prefix s i =
    let start =
      match String.rindex_from s (max 0 (i - 1)) '\n' with Some j when i > 0 -> j + 1 | _ -> 0
    in
    String.sub s ~pos:start ~len:(i - start)

  (* The position just past the parenthesis closing the one at [i], if any. *)
  let close_paren s i =
    let n = String.length s in
    let rec go j depth =
      if j >= n then None
      else
        match s.[j] with
        | '(' -> go (j + 1) (depth + 1)
        | ')' -> if depth = 1 then Some (j + 1) else go (j + 1) (depth - 1)
        | _ -> go (j + 1) depth
    in
    go i 0

  let split_top_commas s =
    let parts = ref [] and depth = ref 0 and start = ref 0 in
    String.iteri s ~f:(fun i c ->
        match c with
        | '(' | '<' | '[' | '{' -> Int.incr depth
        | ')' | '>' | ']' | '}' -> Int.decr depth
        | ',' when !depth = 0 ->
            parts := String.sub s ~pos:!start ~len:(i - !start) :: !parts;
            start := i + 1
        | _ -> ());
    List.rev (String.sub s ~pos:!start ~len:(String.length s - !start) :: !parts)

  let param_type param =
    let p = normalize param in
    if
      String.exists p ~f:(fun c -> Char.equal c '*' || Char.equal c '&' || Char.equal c '[')
      || String.is_substring p ~substring:"..."
    then Error "a parameter passed by pointer, reference or array"
    else
      match words p with
      | [] -> Error "an empty parameter"
      | [ ty ] -> Ok ty
      | ws -> Ok (String.concat ~sep:" " (List.drop_last_exn ws))

  let a_macro = "a macro"
  let not_a_function = "no function definition"

  let parameter_types ~key definition =
    let s = strip_comments definition in
    let n = String.length s and k = String.length key in
    let tokens = words (String.map s ~f:(fun c -> if is_ident c then c else ' ')) in
    if List.mem tokens "template" ~equal:String.equal then Error "a template"
    else
      let other = ref false in
      let rec scan i ~macro ~signatures =
        match String.substr_index s ~pattern:key ~pos:i with
        | None -> (macro, List.rev signatures)
        | Some j -> (
            let whole =
              (j = 0 || not (is_ident s.[j - 1])) && (j + k >= n || not (is_ident s.[j + k]))
            in
            let rec skip_ws p = if p < n && Char.is_whitespace s.[p] then skip_ws (p + 1) else p in
            let after = skip_ws (j + k) in
            if (not whole) || after >= n || not (Char.equal s.[after] '(') then
              scan (j + k) ~macro ~signatures
            else if String.is_prefix (String.lstrip (line_prefix s j)) ~prefix:"#" then
              scan (j + k) ~macro:true ~signatures
            else
              match close_paren s after with
              | None ->
                  other := true;
                  scan (j + k) ~macro ~signatures
              | Some past ->
                  let body = skip_ws past in
                  if body < n && Char.equal s.[body] '{' then
                    let params = String.sub s ~pos:(after + 1) ~len:(past - after - 2) in
                    scan past ~macro ~signatures:(normalize params :: signatures)
                  else (
                    other := true;
                    scan past ~macro ~signatures))
      in
      let macro, signatures = scan 0 ~macro:false ~signatures:[] in
      match List.dedup_and_sort signatures ~compare:String.compare with
      | [] when macro -> Error a_macro
      | [] when !other -> Error "a call or a declaration, but no definition the guard can read"
      | [] -> Error not_a_function
      | _ :: _ :: _ -> Error "an overload set, or definitions differing in their parameters"
      | [ params ] ->
          if String.equal params "" || String.equal params "void" then Ok []
          else
            let types = List.map (split_top_commas params) ~f:param_type in
            Result.all types

  (* The C types whose guard is the scalar narrowing rule; any other parameter type (a struct, a
     vector) must be the operand's type exactly. *)
  let scalar_words =
    [
      "const";
      "volatile";
      "signed";
      "unsigned";
      "char";
      "short";
      "int";
      "long";
      "float";
      "double";
      "_Float16";
      "_Bool";
      "bool";
      "HALF_T";
      "int8_t";
      "uint8_t";
      "int16_t";
      "uint16_t";
      "int32_t";
      "uint32_t";
      "int64_t";
      "uint64_t";
      "size_t";
    ]

  let is_scalar ty = List.for_all (words ty) ~f:(List.mem scalar_words ~equal:String.equal)

  let prelude = function
    | C_guards ->
        {|/* gh-ocannl-1768: builtin parameter guards. An argument passes when its type IS the
   parameter's, or when the parameter holds every value of it: C++'s narrowing rule. */
#define ocannl_pg_flt__(T) (__builtin_classify_type((T)0) == 8)
#define ocannl_pg_sgn__(T) ((T)-1 < (T)0)
#define ocannl_pg_holds__(A, P) \
  __builtin_choose_expr(ocannl_pg_flt__(A), ocannl_pg_flt__(P) && sizeof(A) <= sizeof(P), \
    __builtin_choose_expr(ocannl_pg_flt__(P), 0, \
      ocannl_pg_sgn__(A) == ocannl_pg_sgn__(P) ? sizeof(A) <= sizeof(P) \
        : !ocannl_pg_sgn__(A) && sizeof(A) < sizeof(P)))
#define ocannl_pg_scalar__(P, x, msg) ({ _Static_assert( \
  __builtin_types_compatible_p(__typeof__(x), P) || ocannl_pg_holds__(__typeof__(x), P), msg); (x); })
#define ocannl_pg_exact__(P, x, msg) ({ _Static_assert( \
  __builtin_types_compatible_p(__typeof__(x), P), msg); (x); })|}
    | Cxx_guards ->
        {|/* gh-ocannl-1768: builtin parameter guards. A braced initialization rejects a narrowing. */
#if defined(__METAL_VERSION__)
// MSL has native floating types, explicit reference address spaces and no inheritance.
// Its narrowing rule needs only the original expression at the initialization site.
template <typename P> using ocannl_param_metal_type__ = P;
#define ocannl_pg_cxx__(P, x) ocannl_param_metal_type__<P>{(x)}
#else
template <typename T> struct ocannl_pg_plain__ { using type = T; };
template <typename T> struct ocannl_pg_plain__<T&> : ocannl_pg_plain__<T> {};
template <typename T> struct ocannl_pg_plain__<T&&> : ocannl_pg_plain__<T> {};
template <typename T> struct ocannl_pg_integer__ { static constexpr bool value = false; };
#define ocannl_pg_integer_decl__(T) \
  template <> struct ocannl_pg_integer__<T> { static constexpr bool value = true; };
ocannl_pg_integer_decl__(bool)
ocannl_pg_integer_decl__(char)
ocannl_pg_integer_decl__(signed char)
ocannl_pg_integer_decl__(unsigned char)
ocannl_pg_integer_decl__(short)
ocannl_pg_integer_decl__(unsigned short)
ocannl_pg_integer_decl__(int)
ocannl_pg_integer_decl__(unsigned int)
ocannl_pg_integer_decl__(long)
ocannl_pg_integer_decl__(unsigned long)
ocannl_pg_integer_decl__(long long)
ocannl_pg_integer_decl__(unsigned long long)
#undef ocannl_pg_integer_decl__
template <typename T> struct ocannl_pg_integer__<const T> : ocannl_pg_integer__<T> {};
template <typename P, typename A> struct ocannl_pg_check__ {
  // Vendor float classes have integer conversion operators: list initialization alone accepts
  // half-by-VALUE into an integer. Require an explicit conversion for that boundary too.
  static_assert(!ocannl_pg_integer__<P>::value ||
                !__is_class(typename ocannl_pg_plain__<A>::type),
                "gh-ocannl-1768: a class operand converts by value to an integer parameter");
  using type = P;
};
template <typename P, typename A> using ocannl_param_type__ = typename ocannl_pg_check__<P, A>::type;
#define ocannl_pg_cxx__(P, x) ocannl_param_type__<P, decltype((x))>{(x)}
#endif|}

  let guard dialect ~key types =
    let args = List.mapi types ~f:(fun i _ -> Printf.sprintf "ocannl_pg_a%d__" i) in
    let guarded =
      List.mapi (List.zip_exn types args) ~f:(fun i (ty, a) ->
          match dialect with
          | C_guards ->
              Printf.sprintf
                "%s(%s, %s, \"gh-ocannl-1768: %s's parameter %d (%s) narrows its operand\")"
                (if is_scalar ty then "ocannl_pg_scalar__" else "ocannl_pg_exact__")
                ty a key (i + 1) ty
          | Cxx_guards -> Printf.sprintf "ocannl_pg_cxx__(%s, %s)" ty a)
    in
    Printf.sprintf "#define %s(%s) (%s)(%s)" key (String.concat ~sep:", " args) key
      (String.concat ~sep:", " guarded)

  let state : (bool * (string * string) list) option ref = ref None
  let count = Atomic.make 0

  let with_guards ?(guard = true) ?(overrides = []) f =
    let saved = !state in
    state := Some (guard, overrides);
    Exn.protect ~f ~finally:(fun () -> state := saved)

  let active () = !state
  let note_emitted k = ignore (Atomic.fetch_and_add count k : int)
  let emitted () = Atomic.get count
end

(* gh-ocannl-2117: scope collapse assumes that where [Low_level.typed_at ~prec v] holds, the text
   rendered for [v] at [prec] already has the type a local of [prec] is declared with, so the local
   converts nothing and dropping it is exact. Nothing but a compiler can see a rendered type (an
   overload, a literal's suffix, a [bool] from [!]), so under the seam every probed node asserts it
   at compile time. A probe evaluates its operand once and never converts it: in C the statement
   expression's local takes the initializer's own type, in C++ the template deduces it. *)
module Result_type_probes : sig
  type claim = prec:Ops.prec -> Low_level.scalar_t -> bool

  val call : string
  val marker : string
  val prelude : result_probe_dialect -> string
  val wrap : result_probe_dialect -> typ:string -> what:string -> PPrint.document -> PPrint.document
  val describe : prec:Ops.prec -> Low_level.scalar_t -> string
  val with_probes : ?claim:claim -> ?asserted:(Ops.prec -> Ops.prec) -> (unit -> 'a) -> 'a
  val active : unit -> claim option
  val asserted_prec : Ops.prec -> Ops.prec
  val note_emitted : unit -> unit
  val emitted : unit -> int
end = struct
  type claim = prec:Ops.prec -> Low_level.scalar_t -> bool

  let call = "ocannl_result_type__"
  let marker = "gh-ocannl-2117 result type"

  let prelude = function
    | C_probes ->
        Printf.sprintf
          {|/* %s probes: evaluate x once; fail the compile unless its type is T. */
#define %s(T, msg, x) ({ __auto_type ocannl_rt_v__ = (x); _Static_assert( \
  __builtin_types_compatible_p(__typeof__(ocannl_rt_v__), T), msg); ocannl_rt_v__; })|}
          marker call
    | Cxx_probes qualifier ->
        Printf.sprintf
          {|/* %s probes: return x unconverted; fail the compile unless its type is T. */
template <typename A, typename B> struct ocannl_rt_same__ { enum { value = 0 }; };
template <typename A> struct ocannl_rt_same__<A, A> { enum { value = 1 }; };
template <typename T, typename A> %s A %s(A x) {
  static_assert(ocannl_rt_same__<T, A>::value, "%s: the value's type is not T");
  return x;
}|}
          marker qualifier call marker

  let wrap dialect ~typ ~what doc =
    let open PPrint in
    match dialect with
    | C_probes ->
        string
          (Printf.sprintf "%s(%s, \"%s: %s is not %s\", " call typ marker
             (String.substr_replace_all what ~pattern:"\"" ~with_:"'")
             typ)
        ^^ doc ^^ rparen
    | Cxx_probes _ -> string (Printf.sprintf "%s<%s>(" call typ) ^^ doc ^^ rparen

  let describe ~prec (v : Low_level.scalar_t) =
    let node =
      match v with
      | Unop (op, _) -> "unop " ^ Sexp.to_string (Ops.sexp_of_unop op)
      | Binop (op, _, _) -> "binop " ^ Sexp.to_string (Ops.sexp_of_binop op)
      | Ternop (op, _, _, _) -> "ternop " ^ Sexp.to_string (Ops.sexp_of_ternop op)
      | Local_scope _ -> "a scope"
      | Get_local _ -> "a scope read"
      | Get_merge_buffer _ -> "a merge-buffer read"
      | Round_read _ -> "unop Round_prec"
      | Get _ -> "a read"
      | Get_dynamic _ -> "a dynamic read"
      | Constant _ -> "a constant"
      | Constant_bits _ -> "a constant's bits"
      | Embed_index _ -> "an embedded index"
    in
    node ^ " at " ^ Ops.prec_string prec

  let state : (claim * (Ops.prec -> Ops.prec)) option ref = ref None
  let count = Atomic.make 0

  let with_probes ?(claim = fun ~prec v -> Low_level.typed_at ~prec v) ?(asserted = Fn.id) f =
    let saved = !state in
    state := Some (claim, asserted);
    Exn.protect ~f ~finally:(fun () -> state := saved)

  let active () = Option.map !state ~f:fst
  let asserted_prec prec = match !state with Some (_, asserted) -> asserted prec | None -> prec
  let note_emitted () = Atomic.incr count
  let emitted () = Atomic.get count
end

(** The cc builtin a whole-vector widening bridge from 16-bit storage [store_prec] (bf16 or fp16) to
    [lanes] lanes of [prec] calls, [None] for any other storage precision. An f32 bridge at 4, 8 or
    16 lanes -- the widths an x86 register holds, the first also NEON's -- names its width's macro,
    whose arm is one packed instruction where the target has it (gh-ocannl-1072; the 4-lane macro's
    aarch64 arm, gh-ocannl-1158); any other bridge names the portable macro, which the
    width-specific ones fall back to. [C_syntax.vec_bridge] renders the call and
    [test/operations/cc_march_census] compiles the macro this names, so the two cannot disagree. *)
let vec_widen_macro ~store_prec ~prec ~lanes =
  let widen format =
    match (prec, lanes) with
    | Ops.Single_prec _, (4 | 8 | 16) -> Printf.sprintf "OCANNL_VEC_WIDEN_%s_X%d" format lanes
    | _ -> "OCANNL_VEC_WIDEN_" ^ format
  in
  match store_prec with
  | Ops.Bfloat16_prec _ -> Some (widen "BFLOAT16")
  | Ops.Half_prec _ -> Some (widen "HALF")
  | _ -> None

(** The cc builtin a whole-vector narrowing bridge from [lanes] lanes of [prec] back to 16-bit
    storage [store_prec] calls, as {!vec_widen_macro} for the other direction. fp16 at an x86
    register's f32 width names its width's macro, one [vcvtps2ph] where the target has F16C
    (gh-ocannl-1101), and at 4 lanes one [fcvtn] on aarch64 gcc (gh-ocannl-1158): gcc lowers the
    portable [__builtin_convertvector] to [_Float16] one lane at a time. bf16 keeps the portable
    macro at every width: its narrowing is integer arithmetic and a truncating
    [__builtin_convertvector] between unsigned vectors, which gcc 13.4 and 15.2 both lower
    whole-vector at each x86 register's width, as aarch64 gcc 13 to 15 do at NEON's. *)
let vec_narrow_macro ~store_prec ~prec ~lanes =
  let narrow format =
    match (prec, lanes) with
    | Ops.Single_prec _, (4 | 8 | 16) -> Printf.sprintf "OCANNL_VEC_NARROW_%s_X%d" format lanes
    | _ -> "OCANNL_VEC_NARROW_" ^ format
  in
  match store_prec with
  | Ops.Bfloat16_prec _ -> Some "OCANNL_VEC_NARROW_BFLOAT16"
  | Ops.Half_prec _ -> Some (narrow "HALF")
  | _ -> None

(** The locals a register tile's PARTIAL bf16/fp16 column is staged through by [vec_bridge]
    (gh-ocannl-1102), as [(bits, conv)]: the whole vector of its storage bits, and for fp16 that
    vector bit-cast to [HALF_T]. Every line of a staging block names one of them or the column's own
    elements, which is how [test/operations/cc_march_census] finds the block's instructions. *)
let partial_staging_idents = ("ocannl_pv__", "ocannl_pc__")

(** The fixed-name temporaries the statement renderers declare outside every reserved namespace
    (gh-ocannl-2103): a routine-logging [Set] / [Set_dynamic]'s copy of the stored value, a
    routine-logging [Set_local]'s, and a [Set_from_vec]'s vector result. *)
let log_set_temporary = "new_set_v"

let log_set_local_temporary = "new_set_local_v"
let vec_result_temporary = "vec_result"
let fixed_temporaries = [ log_set_temporary; log_set_local_temporary; vec_result_temporary ]

(** {2 Identifiers the emitter derives from a base name (gh-ocannl-1525)}

    Each template [(prefix, suffix)] spells a local the emitter declares, [prefix ^ base ^ suffix],
    from a tensor node's identifier or a loop symbol's ([Indexing.symbol_ident]) or, for an MMA
    fragment, a node's uid. Every emission site spells its name through {!derived_name} and one of
    these, and {!minted_derivations} lists them all, so the kernel code cache's canonical text
    ({!Kernel_code_cache.canonical_kernel}) renames exactly the names the emitter mints: the base
    changes from one candidate's lowering to the next (fresh symbols, fresh tile ids, batch-wide
    disambiguation) while the kernel does not. *)

let derived_name (prefix, suffix) base = prefix ^ base ^ suffix

(* A local array's alias pointer ([local_array_decl ~alias_ptr]). *)
let mem_alias_derivation = ("", "_mem__")

(* The allocation a heap-declared local array's aligned pointer points into ([local_array_decl
   ~heap], gh-ocannl-1669): what [free] takes. *)
let heap_local_derivation = ("", "_heap__")

(* A pool-chunked [Grid] loop's chunk index and bounds. *)
let grid_chunk_derivations = (("", "_chunk"), ("", "_lo"), ("", "_hi"))

(* A lane all-reduce's value and partials, and a warp-shuffle reduction's. *)
let lane_reduce_derivations = (("lred_v_", "__"), ("lred_partials_", "__"))
let warp_reduce_derivations = (("wred_v_", "__"), ("wred_partials_", "__"))

(* An MMA fragment register, named by its node's uid. *)
let mma_fragment_derivation = ("__mma_fragment_", "")

(* A guarded localized accumulator's write-back flag, named by its scope id (gh-ocannl-2500). *)
let acc_touched_derivation = ("ocannl_acc_touched_", "")

let minted_derivations =
  let c, l, h = grid_chunk_derivations in
  [
    mem_alias_derivation;
    heap_local_derivation;
    c;
    l;
    h;
    fst lane_reduce_derivations;
    snd lane_reduce_derivations;
    fst warp_reduce_derivations;
    snd warp_reduce_derivations;
    mma_fragment_derivation;
    acc_touched_derivation;
  ]

(** The cc builtins a register tile's A column widens its rows through, as [(pack, row)], where the
    tile holds [lanes] lanes of [prec] over [store_prec] storage; [None] where each row widens its
    own scalar. [pack] widens one k step's A elements of [lanes] consecutive rows into one vector
    and [row] reads one row's widened scalar back out of it; see {!Builtins_cc} for their arms.

    bf16 and fp16 storage under 4 lanes of f32, i.e. the 16-byte vector NEON has. There the packed
    column costs nothing: NEON's [fmla] takes its multiplier from a vector LANE ([v6.s[r]]), so the
    rows' splats share one register, where per-row scalar widenings spill accumulators. x86 has no
    by-element FMA, so the x86 arms of these builtins reduce to exactly the per-row rendering; the
    fp16 column packs only in clang's aarch64 arm, gcc keeping the per-row form (gh-ocannl-1934).
    The spills measured, and the scheduler behaviour behind them: section "Assembly census and
    compiler differences" of docs/agent-notes/backend-precision-and-simd.md. *)
let vec_widen_rows_macros ~store_prec ~prec ~lanes =
  match (store_prec, prec, lanes) with
  | Ops.Bfloat16_prec _, Ops.Single_prec _, 4 ->
      Some ("OCANNL_VEC_WIDEN_BFLOAT16_ROWS_X4", "OCANNL_VEC_WIDENED_ROW_X4")
  | Ops.Half_prec _, Ops.Single_prec _, 4 ->
      Some ("OCANNL_VEC_WIDEN_HALF_ROWS_X4", "OCANNL_VEC_WIDENED_HALF_ROW_X4")
  | _ -> None

(** The words the C language itself reserves, plus the scaffolding names this module's rendering
    emits unconditionally. Shared by every C-family backend through {!Pure_C_config}, and by
    {!C_syntax.kernel_ident}: a routine and a tensor node are both plain identifiers in the emitted
    source, so they are unsafe on exactly the same words.

    [asm] is in the list even though C89/C99 reserve it only as a common extension: every compiler
    OCANNL emits for (gcc, clang, nvrtc, hiprtc, the Metal front end) treats it as a keyword, which
    is what made [Block_comment "asm"] emit [void asm(] and fail as an "internal" codegen bug
    (gh-ocannl-686). *)
let c_keywords =
  [
    (* C89 keywords *)
    "auto";
    "break";
    "case";
    "char";
    "const";
    "continue";
    "default";
    "do";
    "double";
    "else";
    "enum";
    "extern";
    "float";
    "for";
    "goto";
    "if";
    "int";
    "long";
    "register";
    "return";
    "short";
    "signed";
    "sizeof";
    "static";
    "struct";
    "switch";
    "typedef";
    "union";
    "unsigned";
    "void";
    "volatile";
    "while";
    (* C99 additions *)
    "inline";
    "restrict";
    "_Bool";
    "_Complex";
    "_Imaginary";
    (* C11 additions *)
    "_Alignas";
    "_Alignof";
    "_Atomic";
    "_Generic";
    "_Noreturn";
    "_Static_assert";
    "_Thread_local";
    (* Keywords every compiler in the toolchain set accepts as an extension, or C23 promotes *)
    "asm";
    "typeof";
    (* Scaffolding names emitted by generated code that must not clash with variable names *)
    "log_file";
    "log_file_name";
    "uint32_t";
    "uint64_t";
  ]

(** Macro names the C-family preludes' unconditional includes define ([<stdio.h>], [<math.h>],
    [<string.h>], [<stdlib.h>], [<stdint.h>]). Macros are the half of the standard library that
    NOTHING can shadow -- a parameter or a local named [NAN] expands mid-declaration and the kernel
    fails to parse -- so these constrain every identifier, tensor-node names included, and belong in
    the shared [ident_blacklist] (gh-ocannl-686). *)
let c_stdlib_macros =
  [
    "NULL";
    "EOF";
    "BUFSIZ";
    "SEEK_SET";
    "SEEK_CUR";
    "SEEK_END";
    "FILENAME_MAX";
    "FOPEN_MAX";
    "TMP_MAX";
    "L_tmpnam";
    "stdin";
    "stdout";
    "stderr";
    "NAN";
    "INFINITY";
    "HUGE_VAL";
    "HUGE_VALF";
    "HUGE_VALL";
    "M_PI";
    "M_E";
    "M_SQRT2";
    "FP_NAN";
    "FP_INFINITE";
    "FP_ZERO";
    "FP_SUBNORMAL";
    "FP_NORMAL";
    "FP_ILOGB0";
    "FP_ILOGBNAN";
    "MATH_ERRNO";
    "MATH_ERREXCEPT";
    "fpclassify";
    "isfinite";
    "isinf";
    "isnan";
    "isnormal";
    "signbit";
    "isgreater";
    "isgreaterequal";
    "isless";
    "islessequal";
    "islessgreater";
    "isunordered";
    "RAND_MAX";
    "EXIT_SUCCESS";
    "EXIT_FAILURE";
    "MB_CUR_MAX";
    "INT8_MAX";
    "INT16_MAX";
    "INT32_MAX";
    "INT64_MAX";
    "INT8_MIN";
    "INT16_MIN";
    "INT32_MIN";
    "INT64_MIN";
    "UINT8_MAX";
    "UINT16_MAX";
    "UINT32_MAX";
    "UINT64_MAX";
    "INTMAX_MAX";
    "INTMAX_MIN";
    "UINTMAX_MAX";
    "SIZE_MAX";
    "PTRDIFF_MAX";
    "PTRDIFF_MIN";
    "assert";
    "offsetof";
    "errno";
    "va_start";
    "va_arg";
    "va_end";
    "va_copy";
  ]

(** Function and type names the same unconditional includes declare. Unlike the macros above these
    are ordinary file-scope declarations, and C scoping makes the two cases genuinely different:

    - a routine DEFINITION takes file scope, so [void printf(...)] after [<stdio.h>] is a
      conflicting declaration and [void exp(...)] after [<math.h>] likewise -- an error regardless
      of whether the kernel ever calls either;
    - a parameter or a local legally SHADOWS them, so a tensor node named [exp] is well-formed C and
      always has been.

    So this table constrains routine names only ({!C_syntax.kernel_ident}) and is deliberately kept
    out of [ident_blacklist]: adding it there would rename tensor nodes -- [Tensor.unop]'s
    [~op_label]s are exactly these words ([exp], [log], [sqrt], [tanh]) -- churning goldens to
    prevent a collision that cannot happen. The names a rendering actually CALLS are a separate
    concern already covered by {!op_syntax_idents}, which is what stops a node from shadowing a
    callee the same kernel invokes. *)
let c_stdlib_idents =
  [
    (* Not a library declaration but the standard's own: a hosted program's entry point, whose
       signature clang enforces ("first parameter of 'main' must be of type 'int'") and whose name
       MSL reserves outright (gh-ocannl-707). *)
    "main";
    "FILE";
    "fpos_t";
    "fopen";
    "freopen";
    "fclose";
    "fflush";
    "setbuf";
    "setvbuf";
    "fread";
    "fwrite";
    "fprintf";
    "printf";
    "sprintf";
    "snprintf";
    "vprintf";
    "vfprintf";
    "vsprintf";
    "vsnprintf";
    "fscanf";
    "scanf";
    "sscanf";
    "vscanf";
    "vfscanf";
    "vsscanf";
    "fgetc";
    "getc";
    "getchar";
    "fgets";
    "fputc";
    "putc";
    "putchar";
    "fputs";
    "puts";
    "ungetc";
    "fseek";
    "ftell";
    "rewind";
    "fgetpos";
    "fsetpos";
    "remove";
    "rename";
    "tmpfile";
    "tmpnam";
    "clearerr";
    "feof";
    "ferror";
    "perror";
    "acos";
    "asin";
    "atan";
    "atan2";
    "cos";
    "sin";
    "tan";
    "acosh";
    "asinh";
    "atanh";
    "cosh";
    "sinh";
    "tanh";
    "exp";
    "exp2";
    "expm1";
    "frexp";
    "ldexp";
    "log";
    "log10";
    "log1p";
    "log2";
    "logb";
    "ilogb";
    "modf";
    "scalbn";
    "scalbln";
    "cbrt";
    "fabs";
    "hypot";
    "pow";
    "sqrt";
    "erf";
    "erfc";
    "lgamma";
    "tgamma";
    "ceil";
    "floor";
    "nearbyint";
    "rint";
    "lrint";
    "llrint";
    "round";
    "lround";
    "llround";
    "trunc";
    "fmod";
    "remainder";
    "remquo";
    "copysign";
    "nan";
    "nextafter";
    "nexttoward";
    "fdim";
    "fmax";
    "fmin";
    "fma";
    "acosf";
    "asinf";
    "atanf";
    "atan2f";
    "cosf";
    "sinf";
    "tanf";
    "coshf";
    "sinhf";
    "tanhf";
    "expf";
    "exp2f";
    "logf";
    "log10f";
    "log2f";
    "fabsf";
    "hypotf";
    "powf";
    "sqrtf";
    "cbrtf";
    "ceilf";
    "floorf";
    "roundf";
    "truncf";
    "fmodf";
    "copysignf";
    "fmaxf";
    "fminf";
    "fmaf";
    "erff";
    "tgammaf";
    "lgammaf";
    "rintf";
    "memcpy";
    "memmove";
    "memset";
    "memcmp";
    "memchr";
    "strcpy";
    "strncpy";
    "strcat";
    "strncat";
    "strcmp";
    "strncmp";
    "strcoll";
    "strxfrm";
    "strchr";
    "strrchr";
    "strspn";
    "strcspn";
    "strpbrk";
    "strstr";
    "strtok";
    "strlen";
    "strerror";
    "malloc";
    "calloc";
    "realloc";
    "free";
    "aligned_alloc";
    "abort";
    "exit";
    "_Exit";
    "atexit";
    "system";
    "getenv";
    "bsearch";
    "qsort";
    "abs";
    "labs";
    "llabs";
    "div";
    "ldiv";
    "lldiv";
    "rand";
    "srand";
    "atoi";
    "atol";
    "atoll";
    "atof";
    "strtol";
    "strtoul";
    "strtoll";
    "strtoull";
    "strtod";
    "strtof";
    "strtold";
    "div_t";
    "ldiv_t";
    "lldiv_t";
    "size_t";
    "ptrdiff_t";
    "wchar_t";
    "intptr_t";
    "uintptr_t";
    "intmax_t";
    "uintmax_t";
    "int8_t";
    "int16_t";
    "int32_t";
    "int64_t";
    "uint8_t";
    "uint16_t";
  ]

(** The words C++ reserves on top of {!c_keywords}. CUDA, HIP and MSL are all C++ dialects -- their
    kernels are parsed by a C++ front end even where the emitted body is plain C -- so their
    backends extend the blacklist with this table. Several entries are entirely plausible tensor
    labels or routine names ([class], [new], [operator], [bool], [this], [template]), and a
    collision there is the same misattributed "bug in OCANNL" failure as gh-ocannl-686's [asm]. *)
let cpp_keywords =
  [
    "alignas";
    "alignof";
    "and";
    "and_eq";
    "bitand";
    "bitor";
    "bool";
    "catch";
    "char8_t";
    "char16_t";
    "char32_t";
    "class";
    "compl";
    "concept";
    "consteval";
    "constexpr";
    "constinit";
    "const_cast";
    "co_await";
    "co_return";
    "co_yield";
    "decltype";
    "delete";
    "dynamic_cast";
    "explicit";
    "export";
    "false";
    "friend";
    "mutable";
    "namespace";
    "new";
    "noexcept";
    "not";
    "not_eq";
    "nullptr";
    "operator";
    "or";
    "or_eq";
    "private";
    "protected";
    "public";
    "reinterpret_cast";
    "requires";
    "static_assert";
    "static_cast";
    "template";
    "this";
    "thread_local";
    "throw";
    "true";
    "try";
    "typeid";
    "typename";
    "using";
    "virtual";
    "wchar_t";
    "xor";
    "xor_eq";
  ]

(** Whether [name] lies in the namespace C and C++ reserve for the implementation in every scope: a
    leading double underscore, or an underscore followed by an uppercase letter. That is where the
    vendors put the bulk of what their headers declare -- [__half], [__nv_bfloat16], [__hadd],
    [__expf], [__syncthreads], [__builtin_*] -- so a routine name there is mangled by this rule
    rather than by enumerating any header (gh-ocannl-707). A single leading underscore before a
    lowercase letter is reserved only at file scope in C and is left alone:
    [Assignments.get_name_exn] can produce such names ([_then_...]), and renaming them would buy
    nothing a header declares. *)
let implementation_reserved name =
  String.is_prefix name ~prefix:"__"
  || (String.length name >= 2 && Char.equal name.[0] '_' && Char.is_uppercase name.[1])

(** The predefined macros a C compiler may define OUTSIDE the reserved namespace: GCC and clang
    define [unix] and [linux] (and the others on their targets) in their GNU dialects, the default.
    A routine, or a node, declared under one of them is macro-expanded and does not compile. Every
    other predefined macro is spelled [__x] or [_X], which {!implementation_reserved} closes
    (gh-ocannl-1525 review, gh-ocannl-1338). *)
let system_macro_idents = [ "linux"; "unix"; "i386"; "sun"; "sparc"; "mips"; "vax"; "m68k" ]

type routine_name_probe = {
  prelude : string;
      (** The source every kernel follows: the unconditional includes, with every conditional
          include ahead of them, so a name any kernel's headers declare is measured. *)
  type_spellings : string list;
      (** The dialect's scalar and vector type spellings at its rendered storage widths. *)
  kernel_definition : string -> string;
      (** A minimal kernel DEFINITION of the given name, one line, as the backend declares one. *)
  compile : string -> (unit, string) Result.t;
      (** The backend's runtime compiler on a whole source; [Error] carries its report. *)
  kernel_ident : string -> string;
      (** The backend's routine-name mangling ({!C_syntax.kernel_ident}). *)
  routine_floor_idents : string list;
      (** What routine names avoid besides [vendor_routine_idents]: the node-name blacklist and the
          C library's names. The reserved namespace ({!implementation_reserved}) is a rule, not a
          list. *)
  vendor_routine_idents : string list;  (** The backend's harvested table. *)
}
(** What [tools/vendor_idents.exe] needs from a backend to harvest, by experiment, the names its
    toolchain declares at file scope -- the ones a routine name cannot take (gh-ocannl-707,
    gh-ocannl-1338). Every field is the backend's own: the prelude its kernels start with, the shape
    of its kernel definitions, its runtime compiler under the options its kernels compile with, and
    the routine-name mangling with the tables behind it. *)

(** Every [<prefix><scalar><width>] spelling: the vector-type families GPU dialects declare as
    global type names, which a kernel definition of the same name collides with as "redefinition as
    a different kind of symbol". A generator rather than a list because the families are a grammar
    and the headers instantiate it (sometimes partially, which only makes the generated set a
    superset -- harmless for a routine-name blacklist). *)
let vector_type_names ~prefixes ~scalars ~widths =
  List.concat_map prefixes ~f:(fun prefix ->
      List.concat_map scalars ~f:(fun scalar ->
          List.map widths ~f:(fun width -> prefix ^ scalar ^ Int.to_string width)))

(** {2 Name-caused compile failures (gh-ocannl-707)}

    The reserved-name tables above are a floor, not a proof: a vendor SDK can declare a name after
    the table was harvested. What must hold regardless is that a failure the routine's NAME caused
    says so -- gh-ocannl-686's complaint was a compile error reported as "a bug in OCANNL" while the
    cause, the name, appeared nowhere in it. *)

(** [diagnostic_scopes report] pairs each line of [report], a compiler's failure output, with the
    severity of the diagnostic it belongs to: [`Error] or [`Other] (a warning, note or remark) for a
    diagnostic's header line and the lines after it up to the next header -- the source lines and
    carets the compiler echoes for it -- and [`Unscoped] for lines before the first header. A header
    is a line carrying [<severity>:] (or EDG's numbered [<severity> #<n>:]) at its start or after a
    [": "]: gcc's and clang's [file:line:col: error:] (cc, hiprtc, Metal's [program_source:]),
    nvrtc's [file(line): error:], [fatal error:] and EDG's [catastrophic error:] included. A
    point-in-time reading of those formats: an unrecognized one leaves the whole report [`Unscoped].
*)
let diagnostic_scopes report =
  let severities =
    [
      ("fatal error", `Error);
      ("catastrophic error", `Error);
      ("error", `Error);
      ("warning", `Other);
      ("note", `Other);
      ("remark", `Other);
    ]
  in
  let header_severity line =
    let lower = String.lowercase line in
    let len = String.length lower in
    let severity_at pos (word, severity) =
      let after = pos + String.length word in
      if
        after < len
        && String.is_substring_at lower ~pos ~substring:word
        && (Char.equal lower.[after] ':' || String.is_substring_at lower ~pos:after ~substring:" #")
      then Some severity
      else None
    in
    0 :: List.map (String.substr_index_all lower ~may_overlap:false ~pattern:": ") ~f:(( + ) 2)
    |> List.find_map ~f:(fun pos -> List.find_map severities ~f:(severity_at pos))
  in
  List.folding_map (String.split_lines report) ~init:`Unscoped ~f:(fun scope line ->
      let scope = Option.value (header_severity line) ~default:scope in
      (scope, (scope, line)))

(** [routine_name_in_diagnostics ~routine_names report] is the first of [routine_names] (emitted
    spellings) that [report], a compiler's failure output, attributes the failure to, if any. Two
    shapes count, both of them the compiler pointing at the routine's own declaration rather than at
    anything in its body:

    - the report quotes the declaration line, [void <name>(] -- gcc, clang (cc, Metal, hiprtc) and
      nvrtc echo the offending source line, and the emitted header puts the parameters on the lines
      after it, so a quoted [void <name>(] is the name's line and nothing else;
    - an error line names it in quotes (['name'], ["name"], [‘name’]) AND says the name conflicts
      with a declaration ("redefinition of", "conflicting types for", "has already been declared",
      "redeclaration", "different kind of symbol") -- the shape of the declaration's own diagnostic
      when the compiler does not echo the line.

    Both shapes are read in ERROR diagnostics only ({!diagnostic_scopes}): a quoted line belongs to
    the diagnostic whose header precedes it, and one under a note, warning or remark does not count.
    clang's ["note: to match this '('"] quotes [void <name>(] for an error anywhere in the parameter
    list -- a node identifier a macro expands, gh-ocannl-1338's [__LINE__] -- and its
    ["note: previous definition is here"] quotes the first of two colliding declarations, whose
    error quotes the second.

    Deliberately not counted: a quoted name on any other error line --
    ["use of undeclared identifier 'name'"] is about the routine's BODY, where a node or local may
    share the routine's spelling, and blaming the name would both mislead the user and turn a
    schedule decline into a fatal error (PR review) -- nor gcc's ["In function 'name':"] context
    line, which precedes ANY error in the body. *)
let routine_name_in_diagnostics ~routine_names report =
  let scoped = diagnostic_scopes report in
  (* Lines an error diagnostic owns; a line before any recognized header is read as before, so a
     report in a format with no recognized header attributes as it always did. *)
  let in_error = function `Error | `Unscoped -> true | `Other -> false in
  let lines =
    List.filter_map scoped ~f:(fun (scope, line) -> if in_error scope then Some line else None)
  in
  let is_ident_char c = Char.is_alphanum c || Char.equal c '_' in
  let quotes_declaration name =
    let pattern = "void " ^ name ^ "(" in
    List.exists lines ~f:(fun line ->
        List.exists (String.substr_index_all line ~may_overlap:false ~pattern) ~f:(fun i ->
            i = 0 || not (is_ident_char line.[i - 1])))
  in
  let error_line_quotes name =
    let quoted = [ "'" ^ name ^ "'"; "\"" ^ name ^ "\""; "\u{2018}" ^ name ^ "\u{2019}" ] in
    let conflict_phrases =
      [
        "redefinition";
        "conflicting types";
        "conflicting declaration";
        "already been declared";
        "already declared";
        "redeclaration";
        "redeclared";
        "different kind of symbol";
      ]
    in
    List.exists lines ~f:(fun line ->
        let lower = String.lowercase line in
        String.is_substring lower ~substring:"error"
        && List.exists conflict_phrases ~f:(fun substring -> String.is_substring lower ~substring)
        && List.exists quoted ~f:(fun substring -> String.is_substring line ~substring))
  in
  List.find routine_names ~f:(fun name ->
      (not (String.is_empty name)) && (quotes_declaration name || error_line_quotes name))

(** The opening of the sentence a backend's compile-failure report blames OCANNL's codegen with.
    {!codegen_bug_claim} is the only producer, and {!attribute_routine_name_failure} the only
    reader: a report it hands to the user as the routine NAME's failure must not go on to call
    itself "a bug in OCANNL". *)
let codegen_bug_claim_prefix = "This is a bug in OCANNL. Please file an issue with "

(** [codegen_bug_claim ~artifact] is that sentence, asking for [artifact] (the generated source the
    issue should carry). One line, so {!attribute_routine_name_failure} removes exactly it. *)
let codegen_bug_claim ~artifact = codegen_bug_claim_prefix ^ artifact

(** [missing_include report] is whether a failed compile's [report] says a header could not be
    opened. Every backend reports that under the same status as a rejection of the generated code
    (nvrtc's and hiprtc's [*_ERROR_COMPILATION], a non-zero cc exit, Metal's [program_source]
    diagnostic), but it is the toolchain's fault — a missing or incomplete SDK, rocWMMA or system
    header tree — and fails every kernel alike. So the backends that type a compile rejection as a
    decline ({!Schedule_outcome.Backend_rejected} at stage ["compiler"]) leave such a failure
    untyped: declining it would turn a broken installation into a silent "nothing compiled"
    (ahrefs/ocannl#1387). The phrasings: clang's (cc, hiprtc, Metal) ["'x.h' file not found"], gcc's
    ["x.h: No such file or directory"], nvrtc's ["cannot open source file \"x.h\""]. *)
let missing_include report =
  List.exists [ "file not found"; "No such file or directory"; "cannot open source file" ]
    ~f:(fun substring -> String.is_substring report ~substring)

(** [attribute_routine_name_failure ~routine_names exn backtrace] re-raises a failed compile's
    exception: as a [Utils.User_error] naming the routine when {!routine_name_in_diagnostics}
    attributes the failure to a routine's name, unchanged otherwise. [routine_names] pairs each
    emitted spelling with the name the caller asked for. A user error, not a schedule decline: the
    name is shared by every candidate of a search, so the failure would repeat identically, and
    nothing about it is OCANNL's codegen. [?report] overrides the report read off [exn] for a
    backend whose exception embeds more than the compiler's output -- Metal's carries the whole
    source, in which every routine's declaration appears. The attributed message quotes the report
    less every line opening with {!codegen_bug_claim_prefix}, keeping the rest -- the compiler's own
    output in particular -- verbatim: cc's report carries that claim for the unattributed case, and
    here it would contradict the message quoting it (the unattributed re-raise keeps it). *)
let attribute_routine_name_failure ?report ~routine_names exn backtrace =
  match exn with
  | Schedule_outcome.Cause_at
      ( _,
        Schedule_outcome.Backend_rejected
          { severity = Schedule_outcome.(Configuration | Environment); _ } ) ->
      (* A toolchain configuration that compiles no trivial kernel either (gh-ocannl-1350) is not
         the routine name's failure, however the compiler's output echoes its declaration -- a
         configuration-wide [-Werror] does. Nor is a host's refusal of the built library
         (gh-ocannl-1717), whose report names the library's path, which is named after the
         routine. *)
      Stdlib.Printexc.raise_with_backtrace exn backtrace
  | _ -> (
      let report =
        match (report, exn) with
        | Some report, _ -> report
        (* The compiler's report as each backend raises it: a [Failure] (Metal), a
           {!Schedule_outcome.Cause_at} detail (cc), or a toolchain exception whose registered
           printer renders the log (nvrtc, hiprtc). *)
        | None, (Failure report | Invalid_argument report | Utils.User_error report) -> report
        | None, Schedule_outcome.Cause_at (_, cause) -> Schedule_outcome.detail_of_cause cause
        | None, exn -> Stdlib.Printexc.to_string exn
      in
      match routine_name_in_diagnostics ~routine_names:(List.map routine_names ~f:fst) report with
      | None -> Stdlib.Printexc.raise_with_backtrace exn backtrace
      | Some emitted ->
          let given =
            List.Assoc.find routine_names ~equal:String.equal emitted
            |> Option.value ~default:emitted
          in
          let quoted =
            String.split report ~on:'\n'
            |> List.filter ~f:(fun line ->
                not (String.is_prefix line ~prefix:codegen_bug_claim_prefix))
            |> String.concat ~sep:"\n"
          in
          let spelled =
            if String.equal given emitted then Printf.sprintf "%S" given
            else Printf.sprintf "%S (emitted as %S)" given emitted
          in
          Stdlib.Printexc.raise_with_backtrace
            (Utils.User_error
               (Printf.sprintf
                  "The routine name %s does not compile: the compiler's error points at that \
                   routine's declaration, so the name most likely collides with an identifier the \
                   backend's toolchain headers declare, or with another routine of the same batch \
                   (gh-ocannl-707). Rename the routine (the [~name] argument, or the \
                   [Block_comment] label it was derived from). If a fresh name fails the same way, \
                   this is a bug in OCANNL. The compiler's report follows.\n\
                   %s"
                  spelled quoted))
            backtrace)

(** {!C_syntax_config.full_printf_support} for a dialect whose [printf] does support [%g] — every
    backend except Metal, whose MSL [printf] does not. Such a backend still gives the scaled-integer
    rendering up when asked for backend uniformity, so that its routine logs read the same as
    Metal's: the setting is what decides, and it is read here once rather than restated per backend.
*)
let printf_support_unless_uniform () =
  not @@ Utils.get_global_flag ~default:false ~arg_name:"prefer_backend_uniformity"

module Pure_C_config (Input : sig
  val procs : Low_level.t array
  val full_printf_support : bool
end) =
struct
  let procs = Input.procs
  let main_kernel_prefix = ""
  let outline_part_weight () = None
  let buffer_prefix = ""
  let buffer_suffix = fun ~pos:_ -> ""

  (* Signed index arithmetic (docs/design/signed-index-precision.md); the width tracks
     [Ops.index_prec ()]. *)
  let arg_int_prefix = if Utils.settings.large_models then "const int64_t " else "const int32_t "
  let loop_index_type = if Utils.settings.large_models then "int64_t " else "int32_t "
  let extra_args = []
  let typ_of_prec = Ops.c_typ_of_prec
  let constant_literal _prec = c_float_literal
  let supports_f64 = true
  let vec_typ_of_prec = Ops.c_vec_typ_of_prec

  (* The C preludes include only the standard headers, whose declarations {!c_stdlib_idents} and
     {!c_stdlib_macros} already cover. *)
  let vendor_routine_idents = []
  let node_ident_prefix = ""
  let ptr_param_style = `Per_param

  (* Plain C backends bind no hardware axes: annotated loops fall back to serial [for] loops, and
     with no barrier statement and no shared declarations, [compile_proc] lowers explicit barriers
     and workgroup-shared staging to serial barrier-fission
     ({!Low_level.serialize_workgroup_barriers}) instead of emitting them. *)
  let hardware_index ~kind:_ ~slot:_ = None
  let barrier_syntax = None
  let async_copy = None
  let parallel_grid_syntax = `None
  let parallel_grid_chunks = 1
  let vector_file = Vector_file.none
  let vector_style = `Vec_extensions
  let shared_decl_prefix = None
  let restrict_keyword = "restrict"
  let volatile_serial_accumulation = false
  let compiler_contraction_off () = false

  (* Clang defines both [__clang__] and [__GNUC__], so test [__clang__] first. *)
  let vectorize_pragma =
    [
      "#if defined(__clang__)";
      "#pragma clang loop vectorize(enable) interleave(enable)";
      "#elif defined(__GNUC__)";
      "#pragma GCC ivdep";
      "#endif";
    ]

  let barrier_loop_nounroll_pragma = None
  let aligned_local_attr = Some (Printf.sprintf "__attribute__((aligned(%d)))" Ops.buffer_alignment)
  let private_array_cell _ = None
  let heap_local_arrays = false
  let serial_device_scratch_budget () = None

  (* No shuffle intrinsics on plain C backends: a [Workgroup_reduce] accumulation loop renders as
     the serial fallback, which is exactly its serial meaning. *)
  let warp_size = 0

  (* No tile-MMA units on plain C backends: [Tile_mma] renders its scalar fallback under the [lane
     == 0] guard. *)
  let mma_syntax = None
  let mma_operand_loads ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ ~ta:_ ~tb:_ ~a:_ ~b:_ = (false, false)
  let mma_operand_fragments ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ = None
  let mma_arm ~a_prec:_ ~b_prec:_ ~d_prec:_ ~scope:_ = None
  let mma_fragment_syntax = None
  let mma_kernel_prologue ~workgroup_threads:_ ~triples:_ = []
  let mma_kernel_workgroup_bytes ~workgroup_threads:_ ~triples:_ = 0
  let workgroup_allocation_alignment = 1
  let workgroup_start_alignment = 1
  let workgroup_reporting_granule = 1
  let full_printf_support = Input.full_printf_support

  (* The [uint4x32_t] struct the C preludes (and CUDA's and HIP's) define: [uint32_t v[4]]. *)
  let uint4x32_log_lane doc lane = PPrint.(parens doc ^^ string (Printf.sprintf ".v[%d]" lane))

  (* [long long] is the widest type C's variadic promotions name portably, and [%lld] its conversion
     -- available on glibc, musl, the MSVC runtime, nvrtc and hiprtc alike, with no [<inttypes.h>]
     and no [PRId64] string-concatenation dance. The cast is a no-op where [loop_index_type] is
     already [long long] (CUDA, HIP) and a widening no-op where it is [int64_t] (the C backends). *)
  let log_index_arg doc =
    if Utils.settings.large_models then ("%lld", PPrint.(string "(long long)" ^^ doc))
    else ("%d", doc)

  let ternop_syntax prec op v1 v2 v3 =
    let op_prefix, op_infix1, op_infix2, op_suffix = Ops.ternop_c_syntax prec op in
    let open PPrint in
    group
      (string op_prefix ^^ v1 ^^ string op_infix1
      ^^ ifflat (space ^^ v2) (nest 2 (break 1 ^^ v2))
      ^^ string op_infix2
      ^^ ifflat (space ^^ v3) (nest 2 (break 1 ^^ v3))
      ^^ string op_suffix)

  let binop_syntax = default_binop_syntax
  let truth_conversion _ = ("", "")
  let select_blend_policy () = Backend_intf.No_blend
  let select_blend_syntax _prec = None
  let builtin_param_guards = None
  let result_type_probes = C_probes

  let unop_syntax prec op v =
    let op_prefix, op_suffix = Ops.unop_c_syntax prec op in
    let open PPrint in
    group (string op_prefix ^^ v ^^ string op_suffix)

  let vec_unop_syntax prec op v =
    let op_prefix, op_suffix = Ops.vec_unop_c_syntax prec op in
    let open PPrint in
    group (string op_prefix ^^ v ^^ string op_suffix)

  let convert_precision = Ops.c_convert_precision
  let condition_decodes_to_single _ = false

  (* Compute where you store. The backends that override this are the ones without native narrow
     arithmetic; see the signature. *)
  let compute_prec prec = prec

  (* Accumulate where you compute. Every backend overrides at least one of the pair (see the
     signature's coupling note); this default only serves a hypothetical backend whose reductions
     have no wider residency than its arithmetic. *)
  let accum_prec = compute_prec
  let vector_prec_ok = function Ops.Single_prec _ | Ops.Double_prec _ -> true | _ -> false

  (* The names the *language* reserves and the scaffolding this module emits. The names an operator
     rendering emits are not restated here: {!C_syntax} derives them from the backend's own syntax
     functions ({!op_syntax_idents}), so an override cannot drift out of the list. What [c_names]
     adds is the plain-C rendering's share of that -- a floor every C-family backend keeps even
     where it overrides the op to something else, so that a node's code name does not depend on
     which arms a backend happens to shadow. *)
  let ident_blacklist =
    let c_names =
      op_syntax_idents ~ternop_syntax ~binop_syntax ~unop_syntax ~vec_unop_syntax ~convert_precision
    in
    c_keywords @ c_stdlib_macros @ c_names

  let log_channel = Log_file { param_typ = "const char*"; param_name = "log_file_name" }
end

(* Escape literal newlines in a routine-log format string for the backend's log channel: -
   [Log_file]: under [debug_log_to_stream_files] ([for_log_trace_tree]), internal newlines become
   ['$'] while a trailing ['$'] turns into ["\\n"] so each record is one line; otherwise every
   newline becomes ["\\n"]. - [Log_id]: newlines become ['$'] for trace-tree log capture, with a
   trailing ['$'] turned into ["\\n"] under [for_log_trace_tree] so stream-file capture splits
   records on newlines. - [Log_os]: Metal [os_log] terminates each message itself, so a trailing
   newline is stripped and any internal newline becomes ['$']. *)
let escape_log_newlines ~for_log_trace_tree channel base =
  let escape_with ~internal ~trailing_newline =
    let res = String.substr_replace_all base ~pattern:"\n" ~with_:internal in
    if trailing_newline && String.is_suffix res ~suffix:"$" then String.drop_suffix res 1 ^ "\\n"
    else res
  in
  match channel with
  | Log_file _ ->
      escape_with
        ~internal:(if for_log_trace_tree then "$" else "\\n")
        ~trailing_newline:for_log_trace_tree
  | Log_id _ -> escape_with ~internal:"$" ~trailing_newline:for_log_trace_tree
  | Log_os _ ->
      let trimmed =
        if String.is_suffix base ~suffix:"\n" then String.drop_suffix base 1 else base
      in
      String.substr_replace_all trimmed ~pattern:"\n" ~with_:"$"

(** Tokens used for builtin and vendor-header selection. Comments and quoted literals cannot create
    uses, and qualified markers match across whitespace without matching longer names. *)
module Source_tokens : sig
  type t

  val scan : string -> t
  val scan_static : string -> t
  val mentions : t -> string -> bool
  val mentions_indexed : t -> string -> bool
  val joined : t list -> t option
end = struct
  (* [closed]: the text ends outside any comment or literal, so the tokens of it joined to more text
     by a newline are its tokens followed by that text's. *)
  type t = { tokens : string array; closed : bool }

  (* Single-character tokens, shared rather than allocated per occurrence. *)
  let char_tokens = Array.init 256 ~f:(fun c -> String.of_char (Char.of_int_exn c))

  let scan source =
    let n = String.length source in
    let closed = ref true in
    let ident c = Char.is_alphanum c || Char.equal c '_' in
    let rec quoted quote i =
      if i >= n then (
        closed := false;
        n)
      else if Char.equal source.[i] '\\' then quoted quote (i + 2)
      else if Char.equal source.[i] quote then i + 1
      else quoted quote (i + 1)
    in
    let rec block i =
      if i + 1 >= n then (
        closed := false;
        n)
      else if Char.equal source.[i] '*' && Char.equal source.[i + 1] '/' then i + 2
      else block (i + 1)
    in
    let rec line i = if i >= n || Char.equal source.[i] '\n' then i else line (i + 1) in
    let rec word i = if i < n && ident source.[i] then word (i + 1) else i in
    let rec scan i acc =
      if i >= n then List.rev acc
      else if Char.is_whitespace source.[i] then scan (i + 1) acc
      else if i + 1 < n && Char.equal source.[i] '/' && Char.equal source.[i + 1] '*' then
        scan (block (i + 2)) acc
      else if i + 1 < n && Char.equal source.[i] '/' && Char.equal source.[i + 1] '/' then
        scan (line (i + 2)) acc
      else if Char.equal source.[i] '"' || Char.equal source.[i] '\'' then
        scan (quoted source.[i] (i + 1)) ("<literal>" :: acc)
      else if ident source.[i] then
        let j = word (i + 1) in
        scan j (String.sub source ~pos:i ~len:(j - i) :: acc)
      else scan (i + 1) (char_tokens.(Char.to_int source.[i]) :: acc)
    in
    let tokens = Array.of_list (scan 0 []) in
    { tokens; closed = !closed }

  (* gh-ocannl-1675: the scans of text that does not change between preludes -- a backend's includes
     and builtin definitions -- kept per domain, by content: a backend may rebuild the same text
     afresh for every render (CUDA's includes), and a hash and a comparison of it are still far
     cheaper than its scan. Bounded by entry count: a caller that keeps passing new text only
     refills it. *)
  let static_scans =
    let key : (string, t) Hashtbl.t Stdlib.Domain.DLS.key =
      Stdlib.Domain.DLS.new_key (fun () -> Hashtbl.create (module String))
    in
    fun () -> Stdlib.Domain.DLS.get key

  let static_scans_capacity = 1024

  let scan_static source =
    let table = static_scans () in
    match Hashtbl.find table source with
    | Some t -> t
    | None ->
        let t = scan source in
        if Hashtbl.length table >= static_scans_capacity then Hashtbl.clear table;
        Hashtbl.set table ~key:source ~data:t;
        t

  (* The tokens of [parts] joined by newlines, when that is the parts' tokens in order: every part
     but the last ends outside any comment or literal (a newline ends a line comment and separates
     tokens). [None] otherwise, and the joined text has to be scanned. *)
  let joined parts =
    match List.rev parts with
    | [] -> Some { tokens = [||]; closed = true }
    | last :: earlier ->
        if List.for_all earlier ~f:(fun t -> t.closed) then
          Some
            { tokens = Array.concat (List.map parts ~f:(fun t -> t.tokens)); closed = last.closed }
        else None

  let follows tokens j pattern =
    let n = Array.length tokens in
    let rec go j = function
      | [] -> true
      | p :: ps -> j < n && String.equal p tokens.(j) && go (j + 1) ps
    in
    go j pattern

  let mentions { tokens; _ } marker =
    let pattern = Array.to_list (scan marker).tokens in
    (not (List.is_empty pattern)) && Array.existsi tokens ~f:(fun i _ -> follows tokens i pattern)

  (* [mentions] for many markers over one scan: where each token occurs, computed once. *)
  let mentions_indexed { tokens; _ } =
    let at = Hashtbl.create (module String) in
    for i = Array.length tokens - 1 downto 0 do
      Hashtbl.add_multi at ~key:tokens.(i) ~data:i
    done;
    fun marker ->
      match Array.to_list (scan marker).tokens with
      | [] -> false
      | first :: rest ->
          List.exists (Hashtbl.find_multi at first) ~f:(fun i -> follows tokens (i + 1) rest)
end

let source_mentions ~marker source = Source_tokens.mentions (Source_tokens.scan source) marker

let prepend_conditional_includes_scanned ~conditional_includes ~tokens source =
  let headers =
    List.filter_map conditional_includes ~f:(fun (marker, header) ->
        if Source_tokens.mentions tokens marker && not (Source_tokens.mentions tokens header) then
          Some (header ^ "\n")
        else None)
  in
  String.concat headers ^ source

let prepend_conditional_includes ~conditional_includes source =
  prepend_conditional_includes_scanned ~conditional_includes ~tokens:(Source_tokens.scan source)
    source

(** Keep the vendor exception constructor/status while attaching the actual option vector. The
    mapper returns [None] for unrelated exceptions, which retain their original backtrace. *)
let with_compiler_options ~compiler ~options ~enrich compile =
  try compile ()
  with exn ->
    let backtrace = Stdlib.Printexc.get_raw_backtrace () in
    let suffix = "\n" ^ compiler ^ " options: " ^ Compiler_options.render options in
    let exn = Option.value (enrich exn ~suffix) ~default:exn in
    Stdlib.Printexc.raise_with_backtrace exn backtrace

type guard_doc = {
  doc : PPrint.document;
  reads : int list;
      (** Tensor-node UIDs read by [doc] each time {!C_syntax.pp_local_defs} emits it in a hoisted
          guard test. *)
}

type guard_lit = guard_doc Low_level.Scope_order.lit
(** One condition a scope definition's execution is under (gh-ocannl-2145): a short-circuiting
    [Where]'s or gate's, keyed by IR ({!Low_level.Scope_order.key}, gh-ocannl-2213), with its
    rendered test and read metadata as the payload. *)

type scope_def = {
  reads : int list Lazy.t;  (** The locals the body reads. *)
  decl : PPrint.document;  (** The declaration, initialized as the body needs. *)
  zeroed_decl : PPrint.document;
      (** The declaration initialized to zero, emitted for a definition under a condition: a
          discarded arm's local then holds a defined value for the routine log. *)
  body : PPrint.document;
  render_loops : loop_render_entry list;
      (** Per-level loop census entries captured while rendering [body] (reverse emission order),
          published by {!C_syntax.pp_local_defs} when the ordered definition is emitted. *)
  render_stores : store_render_entry list;
      (** Store census entries captured while rendering [body] (reverse emission order), published
          by {!C_syntax.pp_local_defs} when the ordered definition is emitted. *)
  render_reads : int list;
      (** Tensor-node UIDs read while rendering [body], published by {!C_syntax.pp_local_defs} once
          per emitted definition so shared scopes and unrolled loops match emitted reads. *)
}

type local_def = (guard_doc, scope_def) Low_level.Scope_order.entry
(** A scope's definition, emitted ahead of the statement reading it ({!C_syntax.pp_local_defs}), or
    with [def = None] a read of the local at operand position ([Get_local]): the local's [scope] id,
    and the conditions this occurrence is evaluated under, outermost first. A definition runs under
    the conditions every occurrence and every read of its local shares. *)

(* gh-ocannl-2213: the renderer's own test of two conditions being one: their rendered tests are
   spelled alike. A condition is pure and the bodies run before it write only their own locals, so
   two spelled alike in one statement agree; the partition the renderer emits is then decided by
   what it emits, whatever the IR key says, and [check_scope_order] holds the IR-keyed derivation to
   it. *)
let same_test (x : guard_lit) (y : guard_lit) =
  let text (l : guard_lit) =
    let buf = Buffer.create 64 in
    PPrint.ToBuffer.compact buf l.payload.doc;
    Buffer.contents buf
  in
  phys_equal x.payload.doc y.payload.doc || String.equal (text x) (text y)

let has_definitions (defs : local_def list) =
  List.exists defs ~f:(fun (d : local_def) -> Option.is_some d.def)

(* gh-ocannl-696: the two assignments a [Scan_loop] renders for one carried scalar besides the
   body's own -- the init [prev = init] ahead of the loop and the rotation [prev = next] at the end
   of every iteration. Every per-local census walks them as the [Set_local]s they render as (through
   [pp_ll]'s [Set_local] arm), so a classification a census would give an explicit assignment is
   given the implicit one too. *)
let scan_implicit_set_locals (c : Low_level.carried) : Low_level.t list =
  [ Set_local (c.prev, c.init); Set_local (c.prev, Get_local c.next) ]

(* The per-unit facts about scope-local scalars that the renderer's precision choices read. Each is
   a whole-unit fact: a [Declare_local] carries no value, so a local's declaration, assignments and
   reads agree on a precision only when it is decided over every statement of the unit at once. The
   sets keyed by the full [Scope_id] -- node and integer, the identity the rendered C name carries
   -- pin a scope without pinning a hand-minted local over another node that shares its integer
   (full ids since gh-ocannl-696). *)
type scope_census = {
  rng : Low_level.Scope_id.t Hash_set.t;
      (* Scopes some [Set_local] of which consumes an RNG conversion: pinned to their node's storage
         precision wholesale (gh-ocannl-517). A superset would only forgo an optimization, never
         mis-render. Keyed per scope, not per tnode (Codex P2 round 2 on PR #396): virtualization
         copies of an rng-consuming node each carry their own rng-mentioning [Set_local], so every
         copy is marked on its own, while an UNRELATED scope over the same tnode -- a
         schedule-minted accumulation into a node that elsewhere consumes rng -- keeps its
         accumulator residency. *)
  carried : Low_level.Scope_id.t Hash_set.t;
      (* gh-ocannl-696: the [prev] and [next] ids of every [Scan_loop]'s carried state. Carried
         state resides at its node's storage precision -- the contract says the node TYPES the
         state, and a recurrence that rounds per step at fp16 is a different function from one kept
         wide -- so it is pinned like [rng], ahead of the accumulator widening. The arithmetic
         feeding an update still runs at compute precision; only the carried value is narrowed per
         iteration. *)
  narrowing : Low_level.Scope_id.t Hash_set.t;
      (* gh-ocannl-1866: scopes every [Set_local] of which is a {!Low_level.narrowing_read} at the
         node's storage precision: what [simplify_llc] did not turn into a {!Low_level.Round_read}
         (gh-ocannl-1975), a dynamic, merge-buffer or local read among them. They take their node's
         storage precision, like [rng] and [carried], so a virtual cast rounds where the local is
         assigned, as the materialized node's store does; a scope that also updates itself is an
         accumulator or a recurrence, and keeps its residency. *)
  get_local_reads : Low_level.Scope_id.t Hash_set.t;
      (* gh-ocannl-1887: every scope a [Get_local] reads anywhere in the unit. The scalar and
         cross-statement CSE leave [Get_local] readers of a [Local_scope]'s local behind, and a
         self-reading value is one too, so [collapse_exact_scopes] leaves all of these alone. *)
  accum : int Hash_set.t;
      (* Scope locals that are reduction ACCUMULATORS (gh-ocannl-663), keyed by the scope integer:
         every [Set_local] to the scope is either an opening init (its value free of the local) or a
         reduce-shaped update ([Low_level.accum_local_update_parts]'s grammar, the FMA form counting
         as Add), all updates under ONE reduction operator -- a general recurrence or a
         mixed-operator sequence keeps its per-iteration narrowing by the source's own semantics and
         disqualifies the scope. Such locals take [accum_prec] instead of [compute_prec], so a
         virtualized or schedule-minted accumulator (Unroll ~materialize / Partition) resides at the
         same width as the widened serial fallback ([try_localize_serial_reduce], which registers
         its codegen-minted scopes in the render context's copy) -- on the backends where the two
         precisions coincide this set is inert. Classified per scope over the scope's own updates
         wherever they sit, which covers [Local_scope] values and the [Declare_local]-lifted form of
         [hoist_cross_statement_cse].

         The residency must be observation-neutral, and it is only while no control flow reads the
         local mid-reduction: a guard observing the accumulator (e.g. [If (local < c)] around [local
         += x]) would execute a DIFFERENT set of iterations under a widened local, since the wide
         value reaches sums the per-step-narrowed one rounds away. So any local read by an [If]
         condition is disqualified (Codex P1 round 2 on PR #396) -- a stronger condition than the
         hoisting license ([scope_updates_reduce_op] demands guard PURITY, because hoisting moves
         the init and store across the guard; residency moves nothing, so a data-dependent guard
         that does not read the local stays eligible). A nested [Local_scope] inside a condition is
         not a read of ITS local at this level: the condition observes only that scope's
         once-narrowed result, which is residency-neutral, and the walk classifies its interior. *)
}

(* One walk over the unit's procs fills every set of {!scope_census}. Its traversal policy is the
   renderer's: a scan's implicit [Set_local]s ({!scan_implicit_set_locals}) are visited as the
   assignments they render as, a [Tile_mma]'s scalar fallback is descended (it renders on decline
   through the same scope precisions), and a [Local_scope]'s body is walked like any statement. No
   set reads another, and every verdict is a set union or a conjunction over the scope's
   occurrences, so the order of the visits is immaterial. *)
let scope_census (procs : Low_level.t array) : scope_census =
  let rng = Hash_set.create (module Low_level.Scope_id) in
  let carried = Hash_set.create (module Low_level.Scope_id) in
  let narrowing_verdicts = Hashtbl.create (module Low_level.Scope_id) in
  let get_local_reads = Hash_set.create (module Low_level.Scope_id) in
  let accum_verdicts = Hashtbl.create (module Int) in
  let classify_accum (id : Low_level.scope_id) v =
    (* [accum_local_update_op] rather than [accum_local_update_parts]: virtualization's guarded-read
       updates — [Where (index-only cond, update, Get_local id)] — are reductions for residency
       purposes (Codex P1 round 3 on PR #396); treating their self-read as a recurrence left a
       virtualized reduction narrow while its materialized serial twin widened, a
       placement-dependent width. *)
    match Low_level.accum_local_update_op ~id v with
    | Some op ->
        Hashtbl.update accum_verdicts id.scope_id ~f:(function
          | None -> `Accum op
          | Some (`Accum op0) when Ops.equal_binop op0 op -> `Accum op
          | Some _ -> `Bad)
    | None ->
        if Low_level.scalar_reads_scope ~id v then
          Hashtbl.set accum_verdicts ~key:id.scope_id ~data:`Bad
  in
  let rec guarding_reads_sc () (llsc : Low_level.scalar_t) =
    match llsc with
    | Low_level.Get_local id -> Hashtbl.set accum_verdicts ~key:id.Low_level.scope_id ~data:`Bad
    | Local_scope _ -> ()
    | other ->
        Low_level.fold_scalar_children
          ~stmt:(fun () _ -> ())
          ~scalar:guarding_reads_sc ~init:() other
  in
  let rec scan_sc () (llsc : Low_level.scalar_t) =
    (match llsc with Get_local id -> Hash_set.add get_local_reads id | _ -> ());
    Low_level.fold_scalar_children ~stmt:scan ~scalar:scan_sc ~init:() llsc
  and scan () (llc : Low_level.t) =
    match llc with
    | Low_level.Scan_loop { carried = carried_state; body; _ } ->
        (* A carried update reads [prev] and writes [next], so [classify_accum] sees no self-update;
           the state's residency is decided by [carried], not by [accum]. *)
        List.iter carried_state ~f:(fun c ->
            Hash_set.add carried c.Low_level.prev;
            Hash_set.add carried c.Low_level.next;
            List.iter (scan_implicit_set_locals c) ~f:(scan ()));
        scan () body
    | If { cond = c, _; body } ->
        guarding_reads_sc () c;
        scan_sc () c;
        scan () body
    | Set_local (id, v) ->
        if Low_level.mentions_rng_conversion v then Hash_set.add rng id;
        let narrowing =
          Low_level.narrowing_read ~scope_prec:(Lazy.force id.Low_level.tn.Tn.storage_prec) v
        in
        Hashtbl.update narrowing_verdicts id ~f:(function
          | Some seen -> seen && narrowing
          | None -> narrowing);
        classify_accum id v;
        scan_sc () v
    | other -> Low_level.fold_stmt_children ~stmt:scan ~scalar:scan_sc ~init:() other
  in
  Array.iter procs ~f:(scan ());
  let narrowing = Hash_set.create (module Low_level.Scope_id) in
  Hashtbl.iteri narrowing_verdicts ~f:(fun ~key ~data -> if data then Hash_set.add narrowing key);
  let accum = Hash_set.create (module Int) in
  Hashtbl.iteri accum_verdicts ~f:(fun ~key ~data ->
      match data with `Accum _ -> Hash_set.add accum key | `Bad -> ());
  { rng; carried; narrowing; get_local_reads; accum }

(* gh-ocannl-1669: the lines declaring a heap [Local] array of [elems] [typ]s under [ident] (over-
   allocate by the alignment, round the pointer up), and the one freeing it. Ahead of
   [ident_blacklist], which reserves what they emit ({!heap_local_idents}). *)
let heap_local_lines ~typ ~ident ~elems ~zero_init =
  let raw = derived_name heap_local_derivation ident in
  let align = Ops.buffer_alignment in
  let size = Printf.sprintf "(size_t)%d * sizeof(%s) + %d" elems typ align in
  [
    Printf.sprintf "void * const %s = %s;" raw
      (if zero_init then "calloc(1, " ^ size ^ ")" else "malloc(" ^ size ^ ")");
    Printf.sprintf "if (!%s) abort();" raw;
    Printf.sprintf "%s * const %s = (%s *)(((uintptr_t)%s + %d) & ~(uintptr_t)%d);" typ ident typ
      raw (align - 1) (align - 1);
  ]

let heap_local_free_line ident =
  Printf.sprintf "free(%s);" (derived_name heap_local_derivation ident)

(* The names the heap declarations emit ([malloc], [free], [uintptr_t], ...), harvested from the
   rendering itself over a placeholder node, so a tensor node never takes one and shadows the call
   (the identifier rule of {!op_syntax_idents}). *)
let heap_local_idents ~typ =
  List.concat_map
    (heap_local_free_line "?"
    :: List.concat_map [ true; false ] ~f:(fun zero_init ->
        heap_local_lines ~typ ~ident:"?" ~elems:1 ~zero_init))
    ~f:extract_idents
  |> List.dedup_and_sort ~compare:String.compare

let serial_scratch_ident = "ocannl_serial_scratch"

(* gh-ocannl-678: per-workgroup shared-tile byte poisoning emitted under serial workgroup lowering,
   harvested into [ident_blacklist] so a tensor labeled [memset] cannot shadow it. *)
let shared_poison_line ~ident ~total_bytes =
  Printf.sprintf "memset(%s, 0xff, %d);" ident total_bytes

let shared_poison_idents = extract_idents (shared_poison_line ~ident:"?" ~total_bytes:0)

(* Whether an operand's own expression -- not a hoisted [Local_scope] body, which renders as
   statements of its own -- holds a NaN [Constant]. *)
let rec holds_nan_literal (s : Low_level.scalar_t) =
  match s with
  | Constant c -> Float.is_nan c
  | Local_scope _ -> false
  | other -> Low_level.exists_scalar_children ~stmt:(fun _ -> false) ~scalar:holds_nan_literal other

(* gh-ocannl-2400: whether [llc] is a single-threaded serial-loop kernel (contains at least one
   [Serial] loop and no hardware-parallel [Grid] / [Workgroup] / [Workgroup_reduce] loop). *)
let is_serial_loop_kernel (llc : Low_level.t) =
  let has_serial = ref false and has_parallel = ref false in
  let rec scan () (l : Low_level.t) =
    match l with
    | For_loop { axis = Serial; body; _ } ->
        has_serial := true;
        scan () body
    | For_loop { axis = Grid | Workgroup | Workgroup_reduce; body; _ } ->
        has_parallel := true;
        scan () body
    (* [If.cond], [Scan_loop.carried] and [Tile_mma.fallback] are not entered. *)
    | If { body; _ } | Scan_loop { body; _ } -> scan () body
    | Tile_mma _ -> ()
    | other -> Low_level.fold_stmt_children ~stmt:scan ~scalar:scan_scalar ~init:() other
  and scan_scalar () (s : Low_level.scalar_t) =
    Low_level.fold_scalar_children ~stmt:scan ~scalar:scan_scalar ~init:() s
  in
  scan () llc;
  !has_serial && not !has_parallel

(* gh-ocannl-2145: a short-circuiting select's arm definitions run under its condition [cond],
   rendered at [cond_prec]. *)
let guard_arms ?(unconverted = false) ~cond ~cond_prec ~v1 ~cond_defs d2 d3 =
  Low_level.Scope_order.arms
    ~key:(Select { cond = v1; prec = cond_prec; unconverted })
    ~payload:cond ~v1 ~cond_defs d2 d3

(* The precision a scope-local scalar is declared, written and read at. The rng carve-out takes
   precedence: a scope whose value consumes an RNG conversion is pinned to the storage precision
   wholesale (gh-ocannl-517), reduction-shaped or not -- and so is a scan's carried state
   (gh-ocannl-696), whose node's precision is the recurrence's semantics. *)
type volatility_event = Accumulation of Low_level.scope_id | Site of volatility_site

type active_mma_accumulator =
  | Active_fragment of Tn.t * string
  | Active_target of Tn.t * Tn.t * mma_operand

type localized_zero_seed = {
  lzs_tn : Tn.t;
  lzs_idcs : Indexing.axis_index array;
  lzs_repeated : Indexing.symbol list;
  mutable lzs_consumed : bool;
}

type render_ctx = {
  grid_census : grid_entry list ref;
  grid_census_enabled : bool;
  grid_pool_available : bool ref;
  volatility_requested : bool ref;
  volatility_census : (string * volatility_site) list ref;
  volatility_census_enabled : bool;
  peel_census : (string * peel_site) list ref;
  peel_census_enabled : bool ref;
  render_census_enabled : bool ref;
  render_loop_census : loop_render_entry list ref;
  render_store_census : store_render_entry list ref;
  render_stmt_reads : int list ref option ref;
  peel_scope_depth : int ref;
  peeled_scope_ids : int Hash_set.t;
  touched_flags : (int, string * bool ref) Hashtbl.t;
      (** Guarded localized accumulators currently being rendered, keyed by [scope_id]: the C flag
          name and whether the opening [Set_local] to [id] has already been rendered
          (gh-ocannl-2500). *)
  mma_census : (string * mma_rendering) list ref;
  mma_scope_census : string list ref;
  mma_emitted_census : emitted_mma list ref;
  mma_census_enabled : bool;
  current_placements : Tn.Placements.t;
      (** Set by [create_render_ctx]: the per-compilation-lineage placement resolution
          (docs/design/context-scoped-memory-modes.md). Codegen both consults and settles placements
          here -- never on the tnode. *)
  current_traced_store : Low_level.traced_store;
      (** Set by [create_render_ctx] so that [pp_ll] can consult per-node tracing info (e.g. to
          elide a [Zero_out] loop that the declaration's [= {0}] already covers). *)
  current_kernel_name : string;
  serial_loop_kernel : bool;
  touched_tns : Tn.t list;
      (** Set once by [create_render_ctx]: {!Low_level.touched_tns_in_order} of this kernel's
          rendered IR, reused by [store_order], outlined part-name disambiguation, and cache keying.
      *)
  store_order : Tn.t list * Tn.t list;
      (** Set once by [create_render_ctx]: [(touched, untouched)] entries of [current_traced_store]
          in canonical {!store_order}, reused by [derive_kparams] and local-array declarations. *)
  lane_selected_writes : Tn.t list;
      (** Set once by [create_render_ctx]: {!Low_level.lane_selected_writes} of this kernel's
          rendered IR, reused by [derive_kparams] and the pooled-pointer prologue. *)
  inserted_collectives : Low_level.inserted_collective list Lazy.t;
      (** Memoized once per kernel by [create_render_ctx]: {!Low_level.inserted_collectives} of this
          kernel's rendered IR for [B.warp_size], forced by [try_lane_all_reduce] and
          [try_warp_reduce] so non-reduction kernels skip the walk and reductions share one result.
      *)
  volatile_accumulation_reads : bool ref;
      (** Whether scalar device loads at the current expression-rendering point must use the Metal
          accumulation workaround. Bracketed narrowly by the two recognized accumulating-statement
          arms below; in particular the opening read of a localized accumulator is outside it. *)
  volatile_accumulation_scope_stack : int list ref;
  volatile_read_observers : bool ref list ref;
  volatile_accumulation_scopes : int Hash_set.t;
  rendered_accumulation_scopes : int Hash_set.t;
  volatility_events : volatility_event list ref;
      (** Reverse emission order, like [volatility_census] itself. Accumulations stay symbolic until
          the whole kernel body has rendered: a [Declare_local] precedes the lifted update that
          decides whether it emitted a volatile read, while an inline [Local_scope] encloses that
          update. Keeping one event stream preserves their order relative to device-memory RMW sites
          in both forms. *)
  current_hardware_axes : Low_level.hardware_axis_info list;
      (** Set by [create_render_ctx]: the kernel's hardware-annotated loops with their positional
          slots (docs/design/axis-types-for-loops.md §1/§5), consulted by [pp_ll]'s [For_loop] case
          to render hardware index bindings. *)
  current_loop_ranges : Affine.Loop_ranges.t;
      (** Every symbol bound by a loop in the routine, with the hull of its iteration ranges. The
          accumulator peel needs the COMPLEMENT: a guard symbol outside this set is bound outside
          every loop -- a static index parameter, a runtime extent -- so it cannot select among an
          enclosing level's iterations, which is what keeps gh-490's runtime-extent guard ([i < s])
          peelable. The ranges are what lets it ask whether the accumulated cell tells two enclosing
          instances apart ([Affine.separates], gh-ocannl-721). *)
  dominating_accum_guards : Low_level.scalar_arg list;
      (** Guards that still enclose both transfers when a reduction is localized. *)
  current_workgroup_shared : Set.M(Tn).t;
      (** Set by [create_render_ctx]: nodes placed in workgroup-shared memory. Their declarations
          carry [shared_decl_prefix] and cannot use [= {0}] (not allowed for
          [__shared__]/[threadgroup]), so their [Zero_out] is never elided. *)
  current_thread_axes : (Indexing.symbol * Low_level.thread_slot) list;
      (** gh-ocannl-959: the legality of every binding this renderer emits, asked of the cells the
          bound threads write ([Low_level.unseparated_thread_write]). Set by [create_render_ctx]:
          [current_active_slots] is the launch's thread identity — the slots register-bound loops of
          extent above one occupy; [current_thread_axes] is every bound loop with its slot: those,
          plus the outermost Grid loops cc renders as pool chunks (a per-loop binding, so a thread
          axis but not a launch slot); a [Workgroup_reduce] lane is a thread only where the warp
          shuffle declines it, which its own rendering decides and asks ([try_warp_reduce]), except
          on a backend with registers but no shuffle, where the lane is bound like a plain axis and
          judged here. [current_kernel_llc] is the whole kernel, which both sites walk: a store's
          judgement needs every loop and guard enclosing it. Storage the threads share is
          device-resident (by the placements) or workgroup-shared; a per-thread local array is one
          array per thread. Raised as a typed schedule cause: under the autotuner one candidate's
          decline, and [Invalid_argument] at the [Context.compile] boundary
          ([Schedule_outcome.exception_of_cause]). *)
  current_active_slots : Low_level.thread_slot list;
  current_kernel_llc : Low_level.t;
  current_deferred_lanes : Indexing.symbol list;
  current_simdgroup_fragments : Set.M(Tn).t;
      (** Marked local accumulator tiles and the one currently being rendered by a backend fragment
          scope. Outside such a scope they retain ordinary local-array semantics. *)
  rendered_simdgroup_fragments : Set.M(Tn).t ref;
      (** The marked fragments some recognized scope rendered through a backend hook, as intrinsic
          fragments: their local arrays are not declared, unless the fragment is also in
          [unscoped_simdgroup_fragments]. *)
  unscoped_simdgroup_fragments : Set.M(Tn).t ref;
      (** The marked fragments a [Tile_mma] rendered into outside a recognized scope, as the local
          array (gh-ocannl-1342: e.g. the trailing copy of a scope a materializing [Unroll] of an
          enclosing loop duplicated, beside a first copy rendered by the hook). *)
  emitted_mma_triples : (Ops.prec * Ops.prec * Ops.prec) list ref;
      (** The [(d, a, b)] storage triples of the tile-MMA emissions a backend hook accepted in this
          kernel (gh-ocannl-1255): what [compile_proc] hands [mma_kernel_prologue], so the kernel
          declares the scratch only an emitted scope reads. *)
  current_swizzled : Low_level.swizzle_kind Map.M(Tn).t;
      (** Set by [create_render_ctx]: nodes stored XOR-swizzled ([Schedule.Stage ~swizzle], see
          {!Low_level.optimized.swizzled}). Scalar element accesses go through [pp_tn_offset] below;
          renderings that assume row-major storage (contiguous vector loads/stores, [Tile_mma]
          intrinsic / register-tiled / fragment paths) must decline these nodes. *)
  widest_vector_bytes : int ref;
      (** The widest GNU C vector a rendering that did not decline declared, in bytes: a kernel past
          32 carries [OCANNL_WIDE_VECTOR_KERNEL] (gh-ocannl-1103, [Builtins_cc] says why). *)
  current_pipelined : Low_level.pipelined_tile Map.M(Tn).t;
      (** Set by [create_render_ctx]: software-pipelined staged tiles
          ([Schedule.Stage ~pipeline_depth], see {!Low_level.optimized.pipelined}), allocated as
          [pt_depth] rotating copies with every element access offset by a buffer-selection term
          ([pp_pipelined_rotation] below). Renderings that assume single-copy storage (contiguous
          vector loads/stores, the register-tiled [Tile_mma] path) must decline these nodes; the
          intrinsic [Tile_mma] arms are fine — their operand pointers carry the rotation term. *)
  current_async_tiles : Set.M(Tn).t;
      (** gh-487 phase 2: the pipelined tiles whose staging copies render asynchronously this proc
          ([B.async_copy] provided, no kernel logging, element size the hardware can copy). Decided
          once by [create_render_ctx]; membership drives both the [Set] case's copy emission and the
          rotor loop's wait+barrier prefix, so the two can never disagree about whether a wait is
          needed. *)
  active_mma_accumulator : active_mma_accumulator option ref;
  current_parallel_grid : Set.M(Indexing.Symbol).t;
      (** Set by [create_render_ctx]: outermost [Grid] loops eligible for pool-backed parallel
          rendering (docs/design/gh-ocannl-164.md), identified by index symbol. Empty unless
          [B.parallel_grid_syntax] renders in parallel. *)
  current_grid_private : Tn.t list Map.M(Indexing.Symbol).t;
      (** Set by [create_render_ctx] alongside [current_parallel_grid]: per eligible [Grid] symbol,
          the [Local]-placement tnodes privatized to per-chunk block-scope declarations inside the
          outermost [Grid] loops binding that symbol (gh-ocannl-469, gh-ocannl-2324: in-kernel
          packed operand tiles and masked fragments, including across sibling segments of a
          [Schedule.Partition] or [full_block_split]). Each loop declares only the subset its own
          body accesses; all of them are excluded from [compile_proc]'s function-scope
          [local_decls]. *)
  current_local_ptr_alias : Set.M(Tn).t;
      (** Set by [create_render_ctx] alongside [current_parallel_grid]: [Local]-placement tnodes
          kept at function scope but accessed inside a pool-parallel Grid loop rendered as a
          blocks-extension [dispatch_apply] ([`Dispatch]). Blocks cannot refer to a declaration with
          an array type, but they capture pointers by value, so [local_decls] declares these behind
          a [const] pointer alias. Always empty for [`Openmp]/[`None]. *)
  zero_out_seen : int Hash_set.t;
      (** Tensor node ids whose [Zero_out] has already been encountered during the current [pp_ll]
          traversal. Only the *first-touch* [Zero_out tn] is made redundant by the declaration's
          [= {0}]; any later [Zero_out tn] (e.g. in [Zero_out tn; Set tn; Zero_out tn], or any
          [Zero_out] reached inside a loop body) is a genuine re-zero and must still emit its loop.
          Cleared per [compile_proc]. *)
  current_localized_zero_seed : localized_zero_seed option ref;
  serial_loop_stack : Indexing.symbol list ref;
      (** Symbols of the serial [for] loops enclosing the current [pp_ll] rendering point (innermost
          first): maintained by the serial loop renderings ([serial_loop]), consulted by the [Set]
          case's [volatile_serial_accumulation] rule and by [pp_pipelined_rotation]. *)
  accum_scope_ids : int Hash_set.t;
  store_source : (Low_level.t -> string) Lazy.t;
      (** gh-ocannl-2855: render-time [%cd] printer for every logged store whose [debug] is blank
          (both pre-schedule stores left unannotated by {!Low_level.optimize} and stores synthesized
          by a schedule or {!Low_level.serialize_workgroup_barriers}). Mints display identifiers
          once over the batch's [B.procs] with trailing ["__"] reserved for emitter temporaries so
          every segment and store shares one mapping; never forced when routine logging is off or
          every store already carries an explicit [debug] text. *)
}

let wrap_conversion (pre, post) doc =
  let open PPrint in
  if String.is_empty pre && String.is_empty post then doc
  else group (string pre ^^ doc ^^ string post)

let record_accumulation_scope ctx (id : Low_level.scope_id) =
  if
    ctx.volatility_census_enabled
    && Hash_set.mem ctx.accum_scope_ids id.scope_id
    && not (Hash_set.mem ctx.rendered_accumulation_scopes id.scope_id)
  then begin
    Hash_set.add ctx.rendered_accumulation_scopes id.scope_id;
    ctx.volatility_events := Accumulation id :: !(ctx.volatility_events)
  end

let with_volatile_accumulation_reads ctx ?(scope_ids = []) enabled f =
  let saved = !(ctx.volatile_accumulation_reads) in
  let saved_scopes = !(ctx.volatile_accumulation_scope_stack) in
  let saved_observers = !(ctx.volatile_read_observers) in
  let emitted = ref false in
  ctx.volatile_accumulation_reads := saved || enabled;
  if enabled then begin
    ctx.volatile_accumulation_scope_stack := scope_ids @ saved_scopes;
    ctx.volatile_read_observers := emitted :: saved_observers
  end;
  let restore () =
    ctx.volatile_accumulation_reads := saved;
    ctx.volatile_accumulation_scope_stack := saved_scopes;
    ctx.volatile_read_observers := saved_observers
  in
  let result = Exn.protect ~f ~finally:restore in
  (result, !emitted)

let record_volatile_read ctx () =
  List.iter !(ctx.volatile_read_observers) ~f:(fun seen -> seen := true);
  List.iter
    !(ctx.volatile_accumulation_scope_stack)
    ~f:(Hash_set.add ctx.volatile_accumulation_scopes)

(* [routine_names]: the kernel function names in [proc_doc] — their declarations (and the
   name-echoing comments) are token occurrences the usage scan below must not count as builtin uses.
   Since gh-ocannl-686 the names arriving here are {!kernel_ident}-mangled, so a routine name can no
   longer BE a builtin key: a colliding one was renamed before it reached codegen, and the kernel's
   own token no longer matches the key. The exclusion is kept as the backstop for that guarantee — a
   routine named exactly like a builtin cannot genuinely use it (the definition would be a duplicate
   C symbol), so dropping the name from the scan degrades a pathological collision from silent
   helper injection — which on CUDA could raise the architecture floor past the device (Codex P2 on
   PR #317, round 4) — into an ordinary compile error naming the conflict. *)
let render_doc doc =
  let doc_buffer = Buffer.create 4096 in
  PPrint.ToBuffer.pretty 1.0 110 doc_buffer doc;
  Buffer.contents doc_buffer

(** The source of kernels already rendered to text: [includes], the definitions of the [builtins]
    the kernels use, then [doc_string]. A dialect supplies its [builtin_param_guards] and
    [result_type_probes]. *)
let prepend_builtins_to_text ~builtin_param_guards ~result_type_probes ?(conditional_includes = [])
    ~routine_names ~includes ~builtins ~doc_string () =
  let result_buffer = Buffer.create 4096 in
  Buffer.add_string result_buffer includes;
  Buffer.add_string result_buffer "\n";

  (* Collect all needed keys, including dependencies. A key is "used" when it occurs as a whole
     C identifier token in the KERNEL source, not as an arbitrary substring: only direct uses
     appear there (intra-builtin needs are the explicit dependency lists), and every direct use
     — a call, a type name — is a token. Substring matching over-included on longer identifiers
     containing a key, which was harmless noise until a key gained an architecture floor: a
     ROUTINE named [ocannl_cp_async4_probe] would inject the sm_80 [cp.async] helper into a
     pre-Ampere kernel and [gpu_arch_options] would then emit PTX that device cannot load
     (Codex P2 on PR #317, round 3; routine names are not covered by the tensor-identifier
     blacklist). *)
  (* Comments and string literals are not uses either: [Comment] statements render arbitrary
     text as [/* ... */] and the debug-log mode renders node names into printf format literals,
     so a stray helper token there would activate a builtin — and, on CUDA, its architecture
     floor — without any call (Codex P2 on PR #317, round 5). Strip both before scanning;
     genuine uses are code tokens and survive. Removed regions become a single space so tokens
     cannot concatenate across them. *)
  let tokens = Source_tokens.scan doc_string in
  let mentions_token = Source_tokens.mentions_indexed tokens in
  (* gh-ocannl-1768: under the parameter-guard seam, a backend with a guard dialect takes the seam's
     definition overrides, and guards every function its prelude defines -- a function only a macro
     of the table calls included, since that macro expands at its use in the kernel, after the
     guards. *)
  let guards =
    match (Param_guards.active (), builtin_param_guards) with
    | Some (guard, overrides), Some dialect -> Some (overrides, Option.some_if guard dialect)
    | _ -> None
  in
  let builtins =
    match guards with
    | None -> builtins
    | Some (overrides, _) ->
        List.iter overrides ~f:(fun (key, _) ->
            if not (List.exists builtins ~f:(fun (k, _, _) -> String.equal k key)) then
              invalid_arg ("C_syntax.Param_guards: no builtin to override named " ^ key));
        List.map builtins ~f:(fun ((key, _, deps) as entry) ->
            match List.Assoc.find overrides ~equal:String.equal key with
            | Some definition -> (key, definition, deps)
            | None -> entry)
  in
  let used =
    List.filter_map builtins ~f:(fun (key, _, _) ->
        if (not (List.mem routine_names key ~equal:String.equal)) && mentions_token key then
          Some key
        else None)
  in
  let definitions = builtin_definitions builtins ~keys:used in
  List.iter definitions ~f:(fun definition ->
      Buffer.add_string result_buffer definition;
      Buffer.add_string result_buffer "\n");
  (* gh-ocannl-1675: the text is its parts joined by newlines, so its tokens are theirs -- the
     includes' and the definitions', scanned once per domain, then the guards' and the kernels',
     scanned above -- whenever no part ends inside a comment or literal ([Source_tokens.joined]).
     Scanning the whole prelude again for every kernel was most of what an all-hit Metal link paid,
     where the kernel code cache builds each kernel's key. *)
  let parts = ref (List.rev_map definitions ~f:Source_tokens.scan_static) in
  parts := !parts @ [ Source_tokens.scan_static includes ];
  Option.iter (Option.bind guards ~f:snd) ~f:(fun dialect ->
      let guarded =
        List.filter_map builtins ~f:(fun (key, definition, _) ->
            if not (List.mem definitions definition ~equal:phys_equal) then None
            else
              match Param_guards.parameter_types ~key definition with
              | Ok (_ :: _ as types) -> Some (Param_guards.guard dialect ~key types)
              | Ok [] | Error _ -> None)
      in
      if not (List.is_empty guarded) then (
        Param_guards.note_emitted (List.length guarded);
        List.iter (Param_guards.prelude dialect :: guarded) ~f:(fun line ->
            parts := Source_tokens.scan line :: !parts;
            Buffer.add_string result_buffer line;
            Buffer.add_string result_buffer "\n")));
  (* gh-ocannl-2117: the result-type probes' helpers, under their test seam. *)
  if Option.is_some (Result_type_probes.active ()) && mentions_token Result_type_probes.call then (
    let line = Result_type_probes.prelude result_type_probes in
    parts := Source_tokens.scan line :: !parts;
    Buffer.add_string result_buffer line;
    Buffer.add_string result_buffer "\n");
  Buffer.add_string result_buffer doc_string;
  let source = Buffer.contents result_buffer in
  let tokens =
    match Source_tokens.joined (List.rev (tokens :: !parts)) with
    | Some tokens -> tokens
    | None -> Source_tokens.scan source
  in
  prepend_conditional_includes_scanned ~conditional_includes ~tokens source

open Indexing
open Doc_helpers

(* An embedded index that renders as a sum (more than one term) must be parenthesized when spliced
   into an operator context; single-term indices bind at least as tightly as [/], [%] and
   friends. *)
let affine_needs_parens = function
  | Indexing.Affine { symbols; offset } -> (List.length symbols + if offset = 0 then 0 else 1) > 1
  | _ -> false

(* The row-major flat offset of an access: Horner over the axes, where [axis_doc i] renders the
   [i]-th index. Axes whose index renders empty (a [Sub_axis] folded into its neighbour) drop out of
   the sum while still contributing their stride. *)
let pp_offset_by ~axis_doc dims n =
  let open PPrint in
  if n = 0 then string "0"
  else begin
    let doc = ref (axis_doc 0) in
    for i = 1 to n - 1 do
      let idx_doc = axis_doc i in
      if PPrint.is_empty !doc then doc := idx_doc
      else if PPrint.is_empty idx_doc then
        doc := parens !doc ^^ string (" * " ^ Int.to_string dims.(i))
      else doc := parens !doc ^^ string (" * " ^ Int.to_string dims.(i) ^ " + ") ^^ idx_doc
    done;
    !doc
  end

let pp_array_offset (idcs, dims) =
  pp_offset_by ~axis_doc:(fun i -> pp_axis_index idcs.(i)) dims (Array.length idcs)

(* gh-343: like [pp_array_offset] but at [dyn_axis] splices [dyn_idx_doc] (an integer expression
   derived from a runtime value) instead of the static [axis_index]. Used for [Get_dynamic]. *)
let pp_array_offset_dyn (idcs, dims) ~dyn_axis ~dyn_idx_doc =
  pp_offset_by
    ~axis_doc:(fun i -> if i = dyn_axis then dyn_idx_doc else pp_axis_index idcs.(i))
    dims (Array.length idcs)

let doc_to_string doc =
  let buf = Buffer.create 128 in
  PPrint.ToBuffer.compact buf doc;
  Buffer.contents buf

(* Routine-log format strings. A log statement's format literal splices TEXT -- the [debug]
   rendering of the statement, a comment, the C expression a value came from -- next to the
   conversions its arguments need, and that text can carry a [%] of its own: integer [Mod] renders
   as [(a % b)], whose [% 4)] printf reads as a conversion ([' '] flag, width 4, conversion [')']),
   a compile-time [-Wformat] diagnostic and a run-time mismatch between conversions and arguments.
   So text goes in through [log_literal], which doubles every [%]; and {!debug_float}, whose
   rendering interleaves the two, spells its own conversions with [log_conversion_marker] in place
   of [%], which [log_format_of_debug] turns back into [%] after doubling the text's. *)
let log_literal s = String.substr_replace_all s ~pattern:"%" ~with_:"%%"

(* A byte no rendering of C code, identifiers or numbers produces. *)
let log_conversion_marker = '\001'
let log_conversion spec = String.tr ~target:'%' ~replacement:log_conversion_marker spec

let log_format_of_debug doc =
  String.tr ~target:log_conversion_marker ~replacement:'%' (log_literal (doc_to_string doc))

(* {3 Vector-extension accumulator grids (gh-ocannl-468 / gh-ocannl-469)}

   Emission helpers for grids of vector-register accumulators in the [`Vec_extensions] style. The
   SIMD reduction rendering of [Vectorized] accumulation loops (gh-ocannl-468; ggml's
   [ggml_vec_dot_f32] pattern) uses a 1×N grid — N independent accumulator chains folded at loop
   exit — and the register-tiled [Tile_mma] micro-kernel (gh-ocannl-469) will hold its C-tile as an
   RM×RN grid of vector registers across the fused k-loop. *)

(* Broadcast the scalar VARIABLE [src] across every lane of [vtyp], as an initializer holding
   [lanes] copies of it. The vector extensions splat a scalar operand of a binary operator but have
   no cast or intrinsic form that does it, and the two arithmetic spellings that look like they
   would both change bits the scalar twin keeps — while a remainder loop and the serial fallback
   consume the element itself, so the rendering's BITWISE-equality promise covers every input, not
   merely the well-behaved ones:

   - [((vtyp){0} + x)] normalizes a negative-zero [x] to [+0.0], since IEEE-754 has [(+0.0) + (-0.0)
   = +0.0] (gh-ocannl-615); - [(x - (vtyp){0})], its replacement, is the identity on both zeros —
   but it is still ARITHMETIC, so it quiets a signaling NaN: verified as [0x7f800001 -> 0x7fc00001]
   under gcc [-fsignaling-nans], and by inspection at clang [-O0]. That it usually survives is only
   the optimizer folding the subtraction into a broadcast because nothing requires it to respect
   sNaN — the same "the compiler will probably do the right thing" dependency that [vec_fma_builtin]
   refuses for [a * b + c] (Codex P2 on PR #360).

   An initializer performs no arithmetic — each lane is a copy — so it preserves every bit pattern
   unconditionally. Taking a variable rather than an expression is what keeps that cheap: the
   callers bind the scalar once (the operand can be a memory load under a [convert_precision]
   wrapper), so the [lanes] repetitions below are repetitions of an identifier. *)
let vec_splat ~vtyp ~lanes src =
  let open PPrint in
  string
    (Printf.sprintf "(%s){%s}" vtyp (String.concat ~sep:", " (List.init lanes ~f:(fun _ -> src))))

(* Called where a rendering past its last bail-out declares its [vec_ext_typ]. *)
let note_vector_width ctx ~prec ~lanes =
  ctx.widest_vector_bytes := Int.max !(ctx.widest_vector_bytes) (lanes * Ops.prec_in_bytes prec)

(* {4 Convert-on-load / convert-on-store for narrow storage (gh-ocannl-517)}

   A node stored at a narrow float precision but computed in f32 ({!C_syntax_config.compute_prec})
   reaches a vector register through a conversion. The lane geometry is keyed off the {e compute}
   vector — [lanes] f32 elements, so the narrow side is a half-width vector of [lanes] elements —
   which is the whole point: converting per lane inside the loop body would keep the loop scalar and
   give back the traffic win.

   [vec_bridge] returns the [load]/[store] statement builders for one (storage, compute) pair. It is
   the identity memcpy when they coincide (the pre-gh-517 f32/f64 path, unchanged byte for byte at
   full width; a partial vector crosses lane by lane, gh-ocannl-1071, and so do a bf16 or fp16 one's
   storage bits, gh-ocannl-1102), and otherwise:

   - bf16 is the top 16 bits of an f32, so widening is a zero-extend and a shift, and narrowing is
   [single_to_bfloat16]'s round-to-nearest-even done with vector arithmetic — bitwise what the
   scalar path computes, by construction. - fp16 converts in one instruction on [_Float16] targets.
   Whether the type exists is a C-preprocessor fact the renderer cannot see (gh-ocannl-516's design
   problem), so both arms are emitted under [#if HAS_NATIVE_FLOAT16]. Only the conversion is
   duplicated, never the arithmetic, so this stays a few lines rather than a second copy of the
   kernel body. - everything else (fp8), and every fallback arm, converts per lane through the
   backend's own [convert_precision] — the scalar path's conversion, so parity is not something to
   verify — while the arithmetic around it stays vectorized. *)

let vec_typedef_doc ~ctyp ~name ~bytes =
  PPrint.string (Printf.sprintf "typedef %s %s __attribute__((vector_size(%d)));" ctyp name bytes)

(* The auxiliary typedefs a bridge registered, in name order: a hash table's traversal order would
   make the emitted source depend on hashing, and generated sources are snapshot-compared. *)
let registered_typedefs tbl =
  Hashtbl.to_alist tbl
  |> List.sort ~compare:(fun (a, _) (b, _) -> String.compare a b)
  |> List.map ~f:snd

(* The [lanes]-lane integer vectors a bf16 widening works in -- the storage bits, and the f32 bits
   they shift into -- registered with the kernel's typedefs; their names, as [(u16, u32)]. *)
let bf16_bit_typedefs ~lanes ~need_typedef =
  let u16 = Printf.sprintf "ocannl_vec%du16" lanes in
  let u32 = Printf.sprintf "ocannl_vec%du32" lanes in
  need_typedef u16 (vec_typedef_doc ~ctyp:"unsigned short" ~name:u16 ~bytes:(lanes * 2));
  need_typedef u32 (vec_typedef_doc ~ctyp:"uint32_t" ~name:u32 ~bytes:(lanes * 4));
  (u16, u32)

(* The names of a [rows]×[cols] grid of vector accumulator registers. *)
let vec_acc_grid ~prefix ~rows ~cols : string array array =
  Array.init rows ~f:(fun r -> Array.init cols ~f:(fun c -> Printf.sprintf "%s_%d_%d__" prefix r c))

(* The target builtins spelling a WHOLE-VECTOR [fmax]/[fmin] for this (compute precision, lane
   count), in the shape and with the guard discipline of {!vec_fma_builtin} next door: an arm here
   is preferred over the portable mask blend below, and a compiler that spells it differently falls
   through to that blend rather than failing to compile.

   Only aarch64 has one. gcc's internal NEON [fmax]/[fmin] builtins render as a single [FMAXNM] /
   [FMINNM], which is IEEE 754 [maxNum]/[minNum] and therefore exactly C's [fmax]/[fmin] -- [fmaxnm
   v0.4s, v0.4s, v1.4s] against the blend's compare, or and bit-select. gcc's NaN- propagating
   [FMAX] is a DIFFERENT builtin ([__builtin_aarch64_fmax_nan*]), so the naming does not silently
   hand back the wrong one. x86 has no counterpart worth an arm: the [__builtin_ia32_maxps] family
   and clang's [__builtin_elementwise_max] both return their second operand when either is NaN,
   which is not what [fmax] means, and the blend already compiles to the two packed instructions
   those would be.

   The fp16 arm exists at every [-march]: [__has_builtin(__builtin_aarch64_fmaxv8hf)] is 1 even
   under plain [armv8-a], where the instruction is unavailable, so it takes the same
   [__ARM_FEATURE_FP16_VECTOR_ARITHMETIC] guard the fp16 FMA arm does. It is also the arm that
   MATTERS: gcc scalarizes a 16-bit vector COMPARISON on aarch64, so the blend that costs three
   vector instructions at f32/f64 is scalar code at fp16 (measured in section "Min-max and FMA
   lowering diagnostics" of docs/agent-notes/backend-precision-and-simd.md) -- the one cell of
   [test/operations/cc_march_census]'s matrix this arm exists to close. *)
let vec_minmax_builtin ~prec ~lanes ~op : (string * (dst:string -> src:string -> string)) list =
  let name = match op with Ops.Max -> "fmax" | _ -> "fmin" in
  let builtin suffix = Printf.sprintf "__builtin_aarch64_%s%s" name suffix in
  let neon suffix =
    ( Printf.sprintf "defined(__aarch64__) && __has_builtin(%s)" (builtin suffix),
      fun ~dst ~src -> Printf.sprintf "%s = %s(%s, %s);" dst (builtin suffix) dst src )
  in
  (* Typed in [__fp16], a distinct type from the [_Float16] the emitted vectors carry, so the arm
     casts both ways through a block-local typedef -- the same shape [neon_half_render] uses for the
     fp16 FMA builtin, and for the same reason (gh-ocannl-621). *)
  let neon_half suffix ~bytes =
    ( Printf.sprintf
        "HAS_NATIVE_FLOAT16 && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && __has_builtin(%s)"
        (builtin suffix),
      fun ~dst ~src ->
        Printf.sprintf
          "{ typedef __fp16 ocannl_hfv__ __attribute__((vector_size(%d))); %s = \
           (__typeof__(%s))%s((ocannl_hfv__)%s, (ocannl_hfv__)%s); }"
          bytes dst dst (builtin suffix) dst src )
  in
  match (prec, lanes) with
  | Ops.Single_prec _, 4 -> [ neon "v4sf" ]
  | Ops.Double_prec _, 2 -> [ neon "v2df" ]
  | Ops.Half_prec _, 8 -> [ neon_half "v8hf" ~bytes:16 ]
  | _ -> []

(** The portable whole-vector [Max]/[Min] accumulator update [dst = op(dst, src)] that
    [vec_acc_combine] renders where no target builtin arm applies: a packed compare OR'd with
    [src]'s NaN test, then a bitwise select, so a NaN lane of [src] preserves [dst], as
    [fmax]/[fmin] do, and the vectorized and serial renderings agree. *)
let vec_minmax_blend ~prec ~op ~dst ~src =
  let cmp =
    match op with Ops.Max -> ">=" | Ops.Min -> "<=" | _ -> invalid_arg "vec_minmax_blend"
  in
  (* clang 18 folds a floating self-comparison of widened fp16 back onto the half lanes and
     scalarizes it without AVX512-FP16 (gh-ocannl-1157). Inspect the f32 magnitude bits instead:
     they exceed infinity exactly for a NaN. The comparison's signed integer vector type is also the
     bit-cast type; masking the sign keeps the integer comparison nonnegative. *)
  let nan =
    match prec with
    | Ops.Single_prec _ ->
        Printf.sprintf "(((__typeof__(%s %s %s))%s & 0x7fffffff) > 0x7f800000)" dst cmp src src
    | _ -> Printf.sprintf "(%s != %s)" src src
  in
  Printf.sprintf
    "{ __typeof__(%s %s %s) ocannl_m__ = (%s %s %s) | %s; %s = (__typeof__(%s))((ocannl_m__ & \
     (__typeof__(ocannl_m__))%s) | (~ocannl_m__ & (__typeof__(ocannl_m__))%s)); }"
    dst cmp src dst cmp src nan dst dst dst src

(* [dst = op(dst, src)] on whole vector registers ([src] must also name a register): vector infix
   arithmetic for the ring operators, a COMPARE-AND-SELECT for [Max]/[Min] -- never a per-lane loop
   calling the scalar [fmaxf]/[fminf], which under the default numerics (no [-ffinite-math-only])
   gcc compiles to a libm call per lane (gh-ocannl-649; the census: section "Min-max and FMA
   lowering diagnostics" of docs/agent-notes/backend-precision-and-simd.md). Look for CALLS before
   reasoning about allocation: an opaque call cannot be vectorized at any grid size.

   The faithful whole-vector form is the C definition of [fmax] written out: [fmax(a, b)] is [a]
   when [a >= b] or when [b] is NaN, and [b] otherwise. GNU C vector comparisons yield an
   all-ones/all-zeros integer vector of the element width, so the select is a mask blend
   ({!vec_minmax_blend}), spelled through [__typeof__] so that no auxiliary typedef has to be
   registered, preceded by a target builtin arm where one exists ({!vec_minmax_builtin}). It
   implements what C specifies of [fmax]/[fmin]: the larger (smaller) operand, the non-NaN one when
   exactly one is NaN, a NaN when both are. It agrees with glibc bitwise everywhere except the two
   cases C leaves UNSPECIFIED: which of [+0]/[-0] a tie returns, and which payload a both-NaN pair
   returns. Both are order-dependent under a [Vectorized] retype regardless -- splitting the fold
   into [chains * lanes] independent chains already changes which of several equal-comparing
   operands reaches the final combine -- so neither is a behaviour this could preserve if it tried.

   Two deviations that ARE real, and are accepted rather than unnoticed. A SIGNALING NaN differs in
   both value and flag: glibc's [fmax] propagates it, this selects the numeric operand. It is
   reachable, contrary to what this comment claimed until gh-ocannl-649 review round 1 -- an OCaml
   float carries whatever payload it was built with and [Ndarray.set_from_float] stores it into a
   [Float64] bigarray unnarrowed, so no conversion quiets it on the way to an f64 kernel. And
   [>=]/[<=] are SIGNALING comparisons (C's relational operators are, unlike [!=]), so a quiet NaN
   raises [FE_INVALID] here where [fmax] would not. Neither is chased because GNU C has no quiet
   whole-vector comparison to chase them with -- x86's quiet predicate is reachable only through
   per-width [__builtin_ia32_cmp*] arms carrying an [_CMP_*_OQ] immediate, and the aarch64 arm above
   sidesteps the question entirely since [FMAXNM] does not signal -- and because a kernel runs with
   FP traps disabled, where a raised flag nothing reads costs nothing. A build that enables
   invalid-operation trapping and feeds NaNs to a [Max] reduction is the case this would hurt; it
   does not exist here, and this note is what makes it findable if it comes to.

   Only float precisions reach here at all ([vector_prec_ok]: f32, f64, and fp16 where the target
   has native 16-bit arithmetic), so the blend never has to mean anything on an integer vector.
   [test/operations/cpu_simd_reduction] executes the NaN case, which no structural check can see. *)
let vec_acc_combine ~prec ~lanes ~op ~dst ~src =
  match op with
  | Ops.Add | Ops.Sub | Ops.Mul | Ops.Div ->
      let inf = match op with Ops.Add -> " + " | Sub -> " - " | Mul -> " * " | _ -> " / " in
      PPrint.string (Printf.sprintf "%s = %s%s%s;" dst dst inf src)
  | Ops.Max | Ops.Min -> (
      let open PPrint in
      let blend = string (vec_minmax_blend ~prec ~op ~dst ~src) in
      match vec_minmax_builtin ~prec ~lanes ~op with
      | [] -> blend
      | arms ->
          let first = ref true in
          let chain =
            List.map arms ~f:(fun (guard, render) ->
                let kw = if !first then "#if " else "#elif " in
                first := false;
                string (kw ^ guard) ^^ hardline ^^ string (render ~dst ~src) ^^ hardline)
            |> concat
          in
          chain ^^ string "#else" ^^ hardline ^^ blend ^^ hardline ^^ string "#endif")
  | _ -> invalid_arg "C_syntax.vec_acc_combine: not an accumulation operator"

(* The target builtins spelling a WHOLE-VECTOR fused multiply-add for this (compute precision, lane
   count), most preferred first: each is the preprocessor condition under which the arm exists,
   paired with a rendering of the statement [dst = fma(a, b, dst)]. Empty where nothing is known;
   the guards within one entry are mutually exclusive, so the list becomes a chain of [#elif]s.

   Why this table exists at all: gcc has no generic vector [fma] builtin (clang's
   [__builtin_elementwise_fma], the first arm of [vec_acc_fma], is a clang extension), so on gcc the
   accumulator update falls to the per-lane loop, which gcc mis-compiles in two distinct ways
   (gh-ocannl-614, gh-ocannl-621): it SPILLS the C-tile at -O3, the lane subscripting itself being
   the cause, while ANY form reaching gcc as one vector operation costs the -O2 instruction count at
   -O3; or it SCALARIZES, SLP not reassembling the lane loop, so one lanes-wide FMA becomes [lanes]
   scalar ones with no spill to give it away. The per-width census and the throughput it costs:
   section "SIMD operations and rounding" of docs/agent-notes/backend-precision-and-simd.md.

   Which is why these are builtins and not the obvious [dst = a * b + dst]: that reaches gcc as one
   vector operation too, and allocates perfectly, but it is only MAYBE contracted into an FMA —
   under [cc_backend_fp_contract=off] it measurably is not (a mul and an add, two roundings,
   verified against these builtins), and then each accumulator UPDATE in the vector body would round
   twice where the serial remainder and the serial fallback round once. Be precise about which
   promise that breaks: it is not whole-result bit equality, which never held for a reduction
   anyway. Vector accumulation reassociates -- [vec_acc_grid_fold] folds the register grid into one
   accumulator and [vec_acc_lane_fold] then chains that vector's lanes into a scalar, so the lanes
   accumulate independently and are combined at the end, a different summation order from the serial
   fallback's (which is why the [reproducible] profile pins [cc_vector_bytes=0]). What the three
   paths do promise each other is the rounding of each individual UPDATE: an FMA rounds once, and
   all three spell that same single-rounded operation, so they differ by summation order alone and
   not by the semantics of each step. Every builtin here is fused by definition, so that per-update
   promise holds under every flag; each was checked to render exactly one fused instruction at
   [-ffp-contract=off], computing [a * b + dst]. The masked forms are spelled the way gcc's own
   [<immintrin.h>] spells them: with an all-ones mask and [_MM_FROUND_CUR_DIRECTION] (= 4, i.e. obey
   MXCSR rather than an embedded rounding mode) these calls are character for character what
   [_mm512_fmadd_ps], [_mm512_fmadd_pd], [_mm_fmadd_ph], [_mm256_fmadd_ph] and [_mm512_fmadd_ph]
   expand to, so their semantics are the ISA's rather than something inferred here.

   The AVX-512, AVX512-FP16 and aarch64 rows carry a second guard the AVX/AVX2 rows do not:
   [__has_builtin], which on gcc tracks the enabled target features exactly. It cannot catch a wrong
   signature — that is what the compile checks are for — but it turns "this compiler spells it
   differently" into a fall-through to the per-lane arm rather than a failed kernel compile. The
   cost is that a gcc older than 10, which has no [__has_builtin], takes the per-lane arm at those
   widths (the prelude shims the macro to 0). Which rows have run on which hardware, and what checks
   the rest: sections "Assembly census and compiler differences" and "SIMD widths and narrow-storage
   performance" of the same note. *)
let vec_fma_builtin ~prec ~lanes : (string * (dst:string -> a:string -> b:string -> string)) list =
  let call name extra ~dst ~a ~b = Printf.sprintf "%s = %s(%s, %s, %s%s);" dst name a b dst extra in
  let has name = Printf.sprintf "__has_builtin(%s)" name in
  (* [__FMA__] is x86-only, so these arms self-select away on every other target. The AVX/AVX2
     widths are the shipped, hardware-measured ones (gh-ocannl-614). *)
  let x86 name = ("defined(__FMA__)", call name "") in
  (* AVX-512F: the 512-bit forms take an all-ones write mask and a rounding mode
     ([_MM_FROUND_CUR_DIRECTION] = 4). [__mmask16]/[__mmask8] are [<immintrin.h>] names for plain
     integer types, which is what a kernel writes — it includes no intrinsics header. *)
  let avx512 name mask =
    ( Printf.sprintf "defined(__AVX512F__) && %s" (has name),
      call name (Printf.sprintf ", (%s)-1, 4" mask) )
  in
  (* AVX512-FP16: the VL (128/256-bit) forms take a mask and no rounding argument, the 512-bit one
     takes both. *)
  let avx512fp16 ?(vl = true) ?(round = false) name mask =
    ( Printf.sprintf "HAS_NATIVE_FLOAT16 && defined(__AVX512FP16__)%s && %s"
        (if vl then " && defined(__AVX512VL__)" else "")
        (has name),
      call name (Printf.sprintf ", (%s)-1%s" mask (if round then ", 4" else "")) )
  in
  (* aarch64: gcc's internal NEON [fma] builtins. Undocumented, which is the whole reason for the
     [__has_builtin] guard — [<arm_neon.h>]'s [vfmaq_f32] would be the documented spelling but the
     header cannot be included (its native vector typedefs collide with the emitted pack-struct
     typedefs; see [Builtins_cc.includes]). Inline [fmla] asm was the other candidate and censused
     three instructions per k step worse, so the builtin wins on both counts. *)
  let neon name =
    ( Printf.sprintf "defined(__aarch64__) && defined(__ARM_FEATURE_FMA) && %s" (has name),
      call name "" )
  in
  (* The fp16 NEON builtin is typed in [__fp16], a DISTINCT type from the [_Float16] the emitted
     vectors carry, so its arm casts both ways through a block-local typedef rather than being a
     plain call. (The f32/f64 builtins take the element types the emission already uses.) *)
  let neon_half_render name ~bytes ~dst ~a ~b =
    Printf.sprintf
      "{ typedef __fp16 ocannl_hfv__ __attribute__((vector_size(%d))); %s = \
       (__typeof__(%s))%s((ocannl_hfv__)%s, (ocannl_hfv__)%s, (ocannl_hfv__)%s); }"
      bytes dst dst name a b dst
  in
  let neon_half name ~bytes =
    ( Printf.sprintf "HAS_NATIVE_FLOAT16 && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && %s"
        (has name),
      neon_half_render name ~bytes )
  in
  match (prec, lanes) with
  | Ops.Single_prec _, 4 -> [ x86 "__builtin_ia32_vfmaddps"; neon "__builtin_aarch64_fmav4sf" ]
  | Ops.Single_prec _, 8 -> [ x86 "__builtin_ia32_vfmaddps256" ]
  | Ops.Single_prec _, 16 -> [ avx512 "__builtin_ia32_vfmaddps512_mask" "unsigned short" ]
  | Ops.Double_prec _, 2 -> [ x86 "__builtin_ia32_vfmaddpd"; neon "__builtin_aarch64_fmav2df" ]
  | Ops.Double_prec _, 4 -> [ x86 "__builtin_ia32_vfmaddpd256" ]
  | Ops.Double_prec _, 8 -> [ avx512 "__builtin_ia32_vfmaddpd512_mask" "unsigned char" ]
  | Ops.Half_prec _, 8 ->
      [
        avx512fp16 "__builtin_ia32_vfmaddph128_mask" "unsigned char";
        neon_half "__builtin_aarch64_fmav8hf" ~bytes:16;
      ]
  | Ops.Half_prec _, 16 -> [ avx512fp16 "__builtin_ia32_vfmaddph256_mask" "unsigned short" ]
  | Ops.Half_prec _, 32 ->
      [ avx512fp16 ~vl:false ~round:true "__builtin_ia32_vfmaddph512_mask" "unsigned int" ]
  | _ -> []

(* [dst = fma(a, b, dst)] elementwise-fused on vector registers (single rounding, matching the
   scalar path's [fmaf]/[fma]): clang's [__builtin_elementwise_fma] where available, else the
   target's whole-vector builtins ({!vec_fma_builtin}), else the per-lane fused loop. *)
let vec_acc_fma ~prec ~lanes ~dst ~a ~b =
  let open PPrint in
  (* At fp16 the per-lane fallback must be the *same* fused multiply-add the scalar path emits, or
     the arms of the [#if] -- and the vector rendering and its serial remainder -- would round
     differently: promoting to [fmaf] rounds at float and again at fp16, while a native fp16 FMA
     rounds once. [OCANNL_HALF_FMA] switches on the same target facts as the arms below (clang's
     elementwise builtin, then a native [__builtin_fmaf16]), so every configuration agrees by
     construction (gh-ocannl-516, gh-ocannl-621). *)
  let fma_fn =
    match prec with
    | Ops.Double_prec _ -> "fma"
    | Ops.Half_prec _ -> "OCANNL_HALF_FMA"
    | _ -> "fmaf"
  in
  let builtin_arms =
    vec_fma_builtin ~prec ~lanes
    |> List.map ~f:(fun (guard, render) ->
        string ("#elif " ^ guard) ^^ hardline ^^ string (render ~dst ~a ~b) ^^ hardline)
    |> concat
  in
  string "#if OCANNL_HAS_ELEMENTWISE_FMA"
  ^^ hardline
  ^^ string (Printf.sprintf "%s = __builtin_elementwise_fma(%s, %s, %s);" dst a b dst)
  ^^ hardline ^^ builtin_arms ^^ string "#else" ^^ hardline
  ^^ string
       (Printf.sprintf
          "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) %s[ocannl_l__] = \
           %s(%s[ocannl_l__], %s[ocannl_l__], %s[ocannl_l__]);"
          lanes dst fma_fn a b dst)
  ^^ hardline ^^ string "#endif"

(* [dst = dst + a * b] on vector registers, UNFUSED (gh-ocannl-1457): the register tile's update
   under a compile that pins contraction off, where the scalar fallback and the serial loop it
   stands for round the product and the sum separately and the compiler may not fuse either. *)
let vec_acc_muladd ~prec:_ ~lanes:_ ~dst ~a ~b =
  PPrint.string (Printf.sprintf "%s = %s + %s * %s;" dst dst a b)

(* Fold every register of the grid into [grid.(0).(0)] (a statement list; empty for a 1×1 grid). *)
let vec_acc_grid_fold ~prec ~lanes ~op (grid : string array array) : PPrint.document list =
  let dst = grid.(0).(0) in
  Array.concat_map grid ~f:Fn.id |> Array.to_list
  |> List.filter ~f:(fun s -> not (String.equal s dst))
  |> List.map ~f:(fun src -> vec_acc_combine ~prec ~lanes ~op ~dst ~src)

(* The hardware-axis entry of the loop over [i] in this render, if the loop is
   hardware-annotated. *)
let find_hardware_axis ctx i =
  List.find ctx.current_hardware_axes ~f:(fun a -> Indexing.equal_symbol a.Low_level.ha_index i)

(* The entry of a loop the caller knows is hardware-annotated: [create_render_ctx] tabulates every
   such loop of the kernel ({!Low_level.hardware_axes}), so a miss is an emitter bug. *)
let hardware_axis_exn ctx i =
  match find_hardware_axis ctx i with
  | Some a -> a
  | None ->
      invalid_arg
        ("C_syntax.pp_ll: hardware-annotated loop " ^ symbol_ident i
       ^ " missing from this render context's hardware-axis table")

(* The launch width of the workgroup's [.x] dimension: the largest extent among the slot-0 workgroup
   axes, 1 when there are none. *)
let workgroup_x_extent axes =
  List.fold axes ~init:1 ~f:(fun m a ->
      match a.Low_level.ha_kind with
      | `Workgroup when a.Low_level.ha_slot = 0 -> max m a.Low_level.ha_extent
      | _ -> m)

(* The two warp-shuffle collectives, the cell-target warp reduce ([try_warp_reduce]) and the
   scope-local lane all-reduce ([try_lane_all_reduce]), emit the same lane-level C: what follows is
   that shared text, so the two cannot drift apart. *)

(* [vname = combine(vname, ocannl_shfl_xor(vname, off))] for each stage of the butterfly over
   [width] lanes ({!warp_shuffle_stages}). *)
let shuffle_stages ~combine ~vname ~width =
  let open PPrint in
  separate hardline
    (List.map (warp_shuffle_stages ~width) ~f:(fun off ->
         string (vname ^ " = ")
         ^^ combine (string vname) (string (Printf.sprintf "ocannl_shfl_xor(%s, %d)" vname off))
         ^^ semi))

(* A vectorized rendering's serial tail: the iterations past the last whole vector, through the
   scalar [body]. *)
let simd_tail_loop ~ivar ~to_ body =
  let open PPrint in
  string (Printf.sprintf "for (; %s <= %d; ++%s) {" ivar to_ ivar)
  ^^ nest 2 (hardline ^^ body)
  ^^ hardline ^^ string "}"

(* The one storage classification this renderer makes: workgroup-shared when [compile_proc] placed
   the node there, else device-resident when the placements materialize it, else a per-thread local
   array. Both the binding-legality query (gh-ocannl-959) and the tile-MMA operand sites
   (gh-ocannl-440, gh-ocannl-441) read it -- the latter by coercing to {!mma_space}, which the tags
   are spelled to match and which adds only [`Fragment]. *)
let thread_storage ctx tn : Low_level.thread_storage =
  if Set.mem ctx.current_workgroup_shared tn then `Shared
  else if
    Tn.Placements.is_materialized_force ctx.current_placements tn (Site "959:thread-storage-class")
  then `Device
  else `Thread

(* Keep the virtual query first: both force predicates may settle an undecided placement, and a
   virtual node is not a local array even though [thread_storage] would classify its lack of a
   materialized buffer as [`Thread]. *)
let is_local ctx tn =
  let plc = ctx.current_placements in
  (not (Tn.Placements.is_virtual_force plc tn (Site "431:is-local-virtual-query")))
  && not (Tn.Placements.is_materialized_force plc tn (Site "432:is-local-materialized-query"))

(* After an update to the guarded localized accumulator [id] (gh-ocannl-2500), the line raising its
   flag, so the closing store knows the guard let at least one update through; nothing for an
   unguarded one. *)
let touched_epilogue ctx (id : Low_level.scope_id) =
  match Hashtbl.find ctx.touched_flags id.scope_id with
  | Some (flag, _) -> PPrint.(hardline ^^ string (flag ^ " = 1;"))
  | None -> PPrint.empty

let refuse_unseparated_thread_write ctx ~site ~(deferred : Indexing.symbol list) =
  let thread s = List.Assoc.find ctx.current_thread_axes s ~equal:Indexing.equal_symbol in
  let deferred s = List.mem deferred s ~equal:Indexing.equal_symbol in
  match
    Low_level.unseparated_thread_write ~active:ctx.current_active_slots ~thread ~deferred
      ~storage:(thread_storage ctx) ctx.current_kernel_llc
  with
  | None -> ()
  | Some (tn, idcs, why) ->
      let cell =
        Stdlib.Format.asprintf "%a[%s]" Tn.Debug_name.pp (Tn.debug_name tn)
          (String.concat_array ~sep:", " (Array.map idcs ~f:Affine.axis_index_to_string))
      in
      raise
        (Schedule_outcome.Cause_at
           ( Schedule_outcome.Backend_codegen,
             Schedule_outcome.Illegal_schedule
               {
                 check = "hardware_binding_race";
                 detail =
                   site ^ " writes " ^ cell ^ " from more than one thread: " ^ why
                   ^ ". A store to storage the threads share must own its cell: every active \
                      hardware slot needs a bound loop enclosing it, and the cell's index map has \
                      to separate those loops' symbols over every loop symbol in scope. Mentioning \
                      an axis is not separating it (acc[i + j] under two bound axes collides); a \
                      guard pinning an axis to a literal is one thread along that axis alone, and \
                      a cell it pins may not be touched by other threads from other statements. \
                      Keep the loop Serial, index the cell by the thread, or stage per-thread \
                      cells with a pinned final store (gh-ocannl-959)";
               } ))

let swizzle_of ctx tn = Map.find ctx.current_swizzled tn
let is_swizzled ctx tn = Option.is_some ((swizzle_of ctx) tn)
let is_pipelined ctx tn = Map.mem ctx.current_pipelined tn

(* Elements per 16-byte unit for [Low_level.Swizzle_b128]: [u] and its log, with [units] the
   (power-of-two, checked by [Schedule.Stage]) count of units in one row of [c] elements. *)
let b128_units ~prec ~c =
  let u = 16 / Ops.prec_in_bytes prec in
  (u, Int.floor_log2 u, c / u)

(* The flat-offset rendering for an element access of [tn]'s buffer: row-major [pp_array_offset],
   except for swizzled nodes, where the minor-axis index is permuted per row against the low bits of
   the linearized row prefix [P] — a bijection, so all-element traversals (zeroing) and matched
   read/write pairs are unaffected while same-column accesses from consecutive rows land in distinct
   shared-memory banks. Two granularities (gh-ocannl-481 item 3, D1):

   - [Swizzle_elem]: [P*C + col] becomes [P*C + (col ^ (P & (C-1)))], [C] the minor dim. -
   [Swizzle_b128]: the column's 16-byte-unit index is XORed instead, the offset within the unit
   untouched — [P*C + (((col/u ^ (P & (U-1))) * u) + col%u)] with [u] elements per unit and [U]
   units per row. Whole 16-byte units stay contiguous and 16-byte-aligned, which is what makes the
   layout simultaneously bank-de-conflicted and [ldmatrix]-loadable.

   The prefix expression is emitted twice; downstream C compilers CSE it. *)
let pp_tn_offset ctx tn (idcs, dims) =
  let open PPrint in
  let n = Array.length idcs in
  match (swizzle_of ctx) tn with
  | None -> pp_array_offset (idcs, dims)
  | Some _ when n < 2 -> pp_array_offset (idcs, dims)
  | Some kind -> (
      let c = dims.(n - 1) in
      let prefix_doc =
        pp_array_offset (Array.sub idcs ~pos:0 ~len:(n - 1), Array.sub dims ~pos:0 ~len:(n - 1))
      in
      let col_doc = pp_axis_index idcs.(n - 1) in
      let col_doc = if PPrint.is_empty col_doc then string "0" else col_doc in
      if PPrint.is_empty prefix_doc then col_doc
      else
        let row_base = parens prefix_doc ^^ string (" * " ^ Int.to_string c ^ " + ") in
        match kind with
        | Low_level.Swizzle_elem ->
            row_base
            ^^ parens
                 (parens col_doc ^^ string " ^ "
                 ^^ parens (parens prefix_doc ^^ string (" & " ^ Int.to_string (c - 1))))
        | Low_level.Swizzle_b128 ->
            let u, ushift, units = b128_units ~prec:(Lazy.force tn.Tn.storage_prec) ~c in
            (* C binds [+] tighter than [<<], so the shifted unit index needs its own parens. *)
            let unit_idx =
              parens
                (parens (parens col_doc ^^ string (" >> " ^ Int.to_string ushift))
                ^^ string " ^ "
                ^^ parens (parens prefix_doc ^^ string (" & " ^ Int.to_string (units - 1))))
            in
            row_base
            ^^ parens
                 (parens (unit_idx ^^ string (" << " ^ Int.to_string ushift))
                 ^^ string " + "
                 ^^ parens (parens col_doc ^^ string (" & " ^ Int.to_string (u - 1)))))

(* Whether an operand's storage layout is one the intrinsic arms can be handed: [`Plain] and
   [`Swizzled_b128] are (the latter only when the access is reconstructible from the pointer and
   leading dimension alone — see {!type-mma_layout}), everything else names its decline reason. *)
let operand_layout ctx tn ~ld ~idcs ~dims : [ mma_layout | `Decline of string ] =
  Low_level.mma_operand_layout ((swizzle_of ctx) tn) ~ld ~idcs ~dims

(* An operand tuple carrying a decline reason cannot be handed to an emission hook. *)
let narrow_operand (ptr, ld, space, layout) : mma_operand option =
  match layout with
  | `Decline _ -> None
  | (`Plain | `Swizzled_b128) as layout -> Some (ptr, ld, space, layout)

let narrow_source (ld, space, layout) : mma_source option =
  match layout with
  | `Decline _ -> None
  | (`Plain | `Swizzled_b128) as layout -> Some (ld, space, layout)

(* An addressed operand splits into what the hooks decide by and the address itself. *)
let operand_source ((_, ld, space, layout) : mma_operand) : mma_source = (ld, space, layout)
let operand_ptr ((ptr, _, _, _) : mma_operand) = ptr

let operand_decline (_, _, _, layout) =
  match layout with `Decline reason -> Some reason | `Plain | `Swizzled_b128 -> None

let declinef ctx fmt =
  Printf.ksprintf
    (fun s ->
      if Lazy.force log_declines then
        Stdlib.Printf.eprintf "declined: %s: %s\n%!" ctx.current_kernel_name s)
    fmt

(* Shared traversal for the pool-parallel Grid analyses below: fires [access] for every tensor-node
   access event in program order (a [Set]'s right-hand side fires before its write). [Tile_mma] is
   traversed through its scalar [fallback]: every rendering of the statement (intrinsics, register
   tiling, lane-0 fallback) touches exactly the fallback's tensors over the fallback's index ranges,
   so the fallback IS the statement's access footprint. [on_stmt] observes the statement-level
   events the locals analysis keys on (opaque statements, scope declarations). [kind] tells the
   affine queries how to interpret the index vector: [`Whole] for accesses whose cells are not
   statically known ([Zero_out]'s every-cell write, data-dependent [Set_dynamic]/[Get_dynamic]
   slots, fired with empty indices), [`Vec length] for vectorized writes whose index vector is the
   base of a [length]-cell run ({!Affine.vec_view}). *)
let iter_local_accesses ~access ~on_stmt (root : Low_level.t) : unit =
  let rec go () (llc : Low_level.t) =
    match llc with
    | Low_level.Staged_compilation _ | Workgroup_barrier -> on_stmt `Opaque
    | Scan_loop { carried; body; _ } ->
        (* The carried pair is declared by the construct itself, so under a pool-rendered [Grid]
           body it is per-chunk storage like a [Declare_local] there. *)
        List.iter carried ~f:(fun c ->
            on_stmt (`Declare_local c.Low_level.prev);
            on_stmt (`Declare_local c.Low_level.next);
            go_sc () c.Low_level.init);
        go () body
    | Zero_out tn -> access ~write:true ~kind:`Whole tn [||]
    | Set { tn; idcs; _ } ->
        descend llc;
        access ~write:true ~kind:`Exact tn idcs
    | Set_dynamic { tn; _ } ->
        descend llc;
        access ~write:true ~kind:`Whole tn [||]
    | Set_from_vec { tn; idcs; length; _ } ->
        descend llc;
        access ~write:true ~kind:(`Vec length) tn idcs
    | Set_local (id, _) ->
        on_stmt (`Set_local id);
        descend llc
    | Declare_local { id; _ } -> on_stmt (`Declare_local id)
    (* Exhaustive on statement effects so a new constructor forces a Grid-safety decision while
       shared child descent stays in [fold_stmt_children]. *)
    | Noop | Comment _ | Seq _ | For_loop _ | If _ | Tile_mma _ -> descend llc
  and go_sc () (llsc : Low_level.scalar_t) =
    (match llsc with
    | Local_scope { id; _ } -> on_stmt (`Declare_local id)
    | Get (tn, idcs) -> access ~write:false ~kind:`Exact tn idcs
    | Get_dynamic { tn; _ } -> access ~write:false ~kind:`Whole tn [||]
    (* Exhaustive on scalar buffer reads so a new read form cannot slip past
       [parallel_grid_safe]. *)
    | Get_local _ | Get_merge_buffer _ | Round_read _ | Constant _ | Constant_bits _ | Embed_index _
    | Unop _ | Binop _ | Ternop _ ->
        ());
    Low_level.fold_scalar_children ~stmt:go ~scalar:go_sc ~init:() llsc
  and descend llc = Low_level.fold_stmt_children ~stmt:go ~scalar:go_sc ~init:() llc in
  go () root

(* Per-local access info under a candidate pool-parallel Grid loop's body. *)
type grid_local_info = {
  gl_tn : Tn.t;
  mutable gl_written : bool;
  mutable gl_accs : (bool * [ `Exact | `Whole | `Vec of int ] * Indexing.axis_index array) list;
  mutable gl_count : int;
}

(* The privatization rule's write-dominance check: whether [tn]'s FIRST access (program order) under
   [body] is a standalone covering write — a [Zero_out], or an unguarded [Set] nest that rewrites
   the whole array and COMPLETES before any other access to [tn] executes. The completion
   requirement is structural (Codex P2 on PR #159): the covering [Set]'s per-axis coverage may only
   use loops that enclose NO other access to [tn] — descending from the body root, a loop stays
   usable while every access to [tn] in scope sits inside one child statement, and once siblings
   share the level (e.g. the pack nest followed by its consumer), the loops collected so far are
   discarded and coverage must come from the write's own nest. A write like [for x { tmp[x] = ..;
   use tmp[y] }] therefore declines: its only coverage loop [x] also interleaves the reads, which
   under per-chunk storage would observe missing prior iterations at chunk boundaries. Coverage per
   axis: a fresh usable-loop symbol of matching extent, or a mixed-radix affine combination of such
   symbols, each symbol used once across the index vector — the nest then enumerates every cell.
   Extra enclosing usable loops merely repeat the covering nest (required non-degenerate, or the
   write never executes). *)
let first_access_standalone_covering (tn : Tn.t) (body : Low_level.t) : bool =
  let count_accesses (llc : Low_level.t) =
    let c = ref 0 in
    iter_local_accesses llc
      ~access:(fun ~write:_ ~kind:_ tn2 _ -> if tn2.Tn.uid = tn.Tn.uid then Int.incr c)
      ~on_stmt:(fun _ -> ());
    !c
  in
  let touches llc = count_accesses llc > 0 in
  let dims = Lazy.force tn.Tn.dims in
  (* Coverage by affine query ({!Affine.covers_box}): the nest enumerates every cell exactly once.
     Only the usable [loops] participate as the box environment — coverage through a loop that
     interleaves other accesses to [tn] must not count (see the completion requirement above). *)
  let covering ~loops (idcs : Indexing.axis_index array) =
    let range s =
      List.find_map loops ~f:(fun (s', from_, to_) ->
          if Indexing.equal_symbol s s' then Some (from_, to_) else None)
    in
    Affine.covers_box ~range (Affine.view ~dims idcs)
  in
  let rec stmt (llc : Low_level.t) ~loops =
    match llc with
    | Low_level.Seq _ -> level (Low_level.flat_lines [ llc ]) ~loops
    | For_loop { index; from_; to_; body; _ } ->
        to_ >= from_ && level (Low_level.flat_lines [ body ]) ~loops:((index, from_, to_) :: loops)
    | Zero_out tn2 -> tn2.Tn.uid = tn.Tn.uid
    | Set { tn = tn2; idcs; _ } ->
        (* [count_accesses = 1]: the write itself, so the right-hand side does not read [tn] (a
           read-modify-write is not a covering first access). *)
        tn2.Tn.uid = tn.Tn.uid && count_accesses llc = 1 && covering ~loops idcs
    (* [If] = guarded (partial coverage); dynamic/vector writes, [Tile_mma] operand traffic and a
       scan's serial trajectory are conservatively never covering. *)
    | Noop | Comment _ | Staged_compilation _ | Workgroup_barrier | If _ | Set_dynamic _
    | Set_from_vec _ | Set_local _ | Declare_local _ | Tile_mma _ | Scan_loop _ ->
        false
  and level stmts ~loops =
    match List.filter stmts ~f:touches with
    | [] -> false
    | [ only ] -> stmt only ~loops
    | first :: _ :: _ ->
        (* Later siblings access [tn] too: they run after [first] completes, but the loops collected
           so far re-run them interleaved with [first] — coverage must come from [first]'s own
           nest. *)
        stmt first ~loops:[]
  in
  level (Low_level.flat_lines [ body ]) ~loops:[]

(* The heap form of {!local_array_decl}. *)
let heap_local_decl ~typ ~ident ~zero_init (tn : Tn.t) : PPrint.document =
  PPrint.separate_map PPrint.hardline PPrint.string
    (heap_local_lines ~typ ~ident ~elems:(Tn.num_elems tn) ~zero_init)

(* A [Zero_out] loop is redundant when the array's declaration already initializes it with [= {0}].
   That happens for local (non-virtual, non-materialized) declarations whose traced node has
   [zero_initialized_by_code = true]; see [compile_proc]'s [local_decls]. Materialized (on-device)
   nodes do NOT get [= {0}] (allocation handles zeroing, and is skipped exactly when
   [zero_initialized_by_code] is true), so their [Zero_out] loop must be kept. *)
let zero_out_loop_redundant ctx tn =
  let traced_store = ctx.current_traced_store in
  match Hashtbl.find traced_store tn with
  | Some node ->
      let plc = ctx.current_placements in
      node.Low_level.zero_initialized_by_code
      && (not (Tn.Placements.is_virtual_force plc tn (Site "337:zero-out-loop-redundant")))
      && Poly.equal ((thread_storage ctx) tn) `Thread
  | None -> false

(* A covering zero initializer immediately before a statement can be forwarded into that statement's
   localized serial accumulator when the statement owns every cell it closes. The affine check below
   establishes the dead-store side of the rewrite; [try_localize_serial_reduce] marks the seed
   consumed only after the localization itself has succeeded. Keeping those two decisions separate
   is load-bearing: a vector/SIMD rendering or any localizer refusal still needs the original
   initializer and opening node read. *)
let localized_zero_seed_candidate tn next =
  Option.map (Low_level.zero_seed_candidate tn next) ~f:(fun (write, repeated) ->
      { lzs_tn = tn; lzs_idcs = write.Affine.a_map; lzs_repeated = repeated; lzs_consumed = false })

(* Take one top-level statement without flattening the suffix. Optimized programs are commonly
   right-associated [Seq] trees, so this is constant work there; a left-associated prefix costs only
   the depth of that prefix and the residual tree retains the original suffix wholesale. *)
let rec take_first_statement = function
  | Low_level.Seq (left, right) ->
      let first, left_rest = take_first_statement left in
      let rest =
        match left_rest with None -> right | Some left_rest -> Low_level.Seq (left_rest, right)
      in
      (first, Some rest)
  | statement -> (statement, None)

(* gh-487: the buffer-selection term of a software-pipelined tile, prepended to the intra-copy
   offset ([pp_tn_offset] / [pp_array_offset]) at every access site. Reads select the copy the
   schedule loaded for the current rotor iteration ([rotor % depth]); writes select the copy being
   loaded for the next one ([(rotor + 1) % depth]) — the schedule emits the in-loop load nest one
   iteration ahead — except the prologue load before the rotor loop, which fills copy 0 (matching
   the first iteration's read of [from_ % depth = 0]; the rendering point's position relative to the
   rotor loop is exactly [serial_loop_stack] membership, [from_ = 0] by the tile loops' validation).
   This is the renderer half of the transform's bitwise-identity argument: the IR keeps single-copy
   indices, and every read resolves to the copy holding exactly the values the unpipelined form
   would read. *)
let pp_pipelined_rotation ctx ~is_write tn =
  let open PPrint in
  match Map.find ctx.current_pipelined tn with
  | None -> empty
  | Some { Low_level.pt_depth; pt_rotor } ->
      if List.mem !(ctx.serial_loop_stack) pt_rotor ~equal:Indexing.equal_symbol then
        let counter =
          if is_write then parens (pp_symbol pt_rotor ^^ string " + 1") else pp_symbol pt_rotor
        in
        parens (counter ^^ string (" % " ^ Int.to_string pt_depth))
        ^^ string (" * " ^ Int.to_string (Tn.num_elems tn) ^ " + ")
      else if is_write then (* The prologue load: copy 0 at offset 0. *) empty
      else
        (* No copy of the rotating buffer is the right one here: outside the rotor loop there is no
           rotor value to select with. A schedule that puts such a read there is one this renderer
           cannot express, so it is a typed decline rather than a bare [invalid_arg]: reached as a
           tuner candidate (a pipelined twin surviving into a beam round), an untyped exception is
           classified [Fatal] under [strict_failure_classification] and ends the whole search. At
           the public [Context.compile] boundary [Schedule_outcome.raise_cause] still renders it as
           the same [Invalid_argument] carrying this message. Since gh-ocannl-1231
           [Schedule.op_legality] refuses the moves that produce such a read
           ([Schedule.pipeline_violation] states this fact and the rotor-Serial one below over the
           applied IR), so this is the backstop for schedules that bypass the oracle — and the
           decline is built from the oracle's own typed reason, so the two cannot drift apart in
           wording. *)
        raise
          (Schedule_outcome.Cause_at
             ( Schedule_outcome.Backend_codegen,
               Schedule.pipeline_violation_cause ~site:"C_syntax"
                 (Schedule.Read_outside_rotor { tile = tn; rotor = pt_rotor }) ))

let record_store_render ctx (tn : Tn.t) ~reads rendering =
  if !(ctx.render_census_enabled) then
    ctx.render_store_census :=
      { kernel = ctx.current_kernel_name; tn_uid = tn.Tn.uid; rendering; reads }
      :: !(ctx.render_store_census)

let reads_of_uids uids : (int * int) list =
  let counts = Hashtbl.create (module Int) in
  List.iter uids ~f:(fun uid ->
      Hashtbl.update counts uid ~f:(function None -> 1 | Some n -> n + 1));
  Hashtbl.to_alist counts |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)

type loop_ctx = {
  i : Indexing.symbol;
  from_ : int;
  to_ : int;
  body : Low_level.t;
  axis : Low_level.axis_type;
  in_loop : bool;
  censusing : bool;
}

(* Witness that a [For_loop] arm recorded its {!loop_rendering} in the per-level census before
   rendering its body: every branch of [For_loop] returns this type, so a new loop rendering arm
   cannot be added without naming its constructor. *)
type rendered_loop = Rendered_loop of PPrint.document

let record_loop_render ctx (loop : loop_ctx) rendering =
  if !(ctx.render_census_enabled) then
    ctx.render_loop_census :=
      {
        kernel = ctx.current_kernel_name;
        axis = loop.axis;
        in_peel_scope = !(ctx.peel_scope_depth) > 0;
        rendering;
      }
      :: !(ctx.render_loop_census)

let render_loop ctx loop rendering f =
  record_loop_render ctx loop rendering;
  Rendered_loop (f ())

let without_render_census ctx f =
  let saved = !(ctx.render_census_enabled) in
  ctx.render_census_enabled := false;
  Exn.protect ~f ~finally:(fun () -> ctx.render_census_enabled := saved)

let record_read_render ctx (tn : Tn.t) =
  if !(ctx.render_census_enabled) then
    match !(ctx.render_stmt_reads) with Some acc -> acc := tn.Tn.uid :: !acc | None -> ()

(* Capture the direct reads emitted while rendering a sub-expression, keeping them in the enclosing
   statement's read list (the expression itself is emitted once) and returning them so callers that
   replay the rendered document (such as hoisted scope guards) can charge each replayed emission. *)
let capture_expr_reads ctx f =
  if not !(ctx.render_census_enabled) then (f (), [])
  else
    match !(ctx.render_stmt_reads) with
    | None -> (f (), [])
    | Some outer ->
        let buf = ref [] in
        ctx.render_stmt_reads := Some buf;
        let res = Exn.protect ~f ~finally:(fun () -> ctx.render_stmt_reads := Some outer) in
        let reads = !buf in
        outer := reads @ !outer;
        (res, reads)

let capture_stmt_reads ctx f =
  if not !(ctx.render_census_enabled) then (f (), [])
  else
    let saved = !(ctx.render_stmt_reads) in
    let buf = ref [] in
    ctx.render_stmt_reads := Some buf;
    let r = Exn.protect ~f ~finally:(fun () -> ctx.render_stmt_reads := saved) in
    (r, !buf)

(* Roll back speculative read-census entries recorded during an attempted rendering (such as
   [try_vectorize] / [try_vectorize_reduce]'s [uniform_scalar] calls) if that rendering declines and
   returns [None] or raises. *)
let with_speculative_reads ctx f =
  match !(ctx.render_stmt_reads) with
  | None -> f ()
  | Some acc -> (
      let saved = !acc in
      match f () with
      | Some _ as r -> r
      | None ->
          acc := saved;
          None
      | exception e ->
          acc := saved;
          raise e)

let capture_render_census ctx f =
  let saved_loops = !(ctx.render_loop_census)
  and saved_stores = !(ctx.render_store_census)
  and saved_reads = !(ctx.render_stmt_reads) in
  let read_buf = if !(ctx.render_census_enabled) then Some (ref []) else None in
  ctx.render_loop_census := [];
  ctx.render_store_census := [];
  ctx.render_stmt_reads := read_buf;
  match f () with
  | result ->
      let captured_loops = !(ctx.render_loop_census)
      and captured_stores = !(ctx.render_store_census)
      and captured_reads = match read_buf with Some r -> !r | None -> [] in
      ctx.render_loop_census := saved_loops;
      ctx.render_store_census := saved_stores;
      ctx.render_stmt_reads := saved_reads;
      (result, captured_loops, captured_stores, captured_reads)
  | exception e ->
      ctx.render_loop_census := !(ctx.render_loop_census) @ saved_loops;
      ctx.render_store_census := !(ctx.render_store_census) @ saved_stores;
      ctx.render_stmt_reads := saved_reads;
      raise e

let classify_set_store ctx ~(tn : Tn.t) ~(reads : (int * int) list) (llsc : Low_level.scalar_t) :
    store_rendering =
  let reads_target = Option.value (List.Assoc.find reads ~equal:Int.equal tn.Tn.uid) ~default:0 in
  let rec has_where_update ~scope_id (c : Low_level.t) =
    match c with
    | Low_level.Set_local (id, Ternop (Ops.Where, _, _, _)) -> id.Low_level.scope_id = scope_id
    | other ->
        Low_level.exists_stmt_children ~stmt:(has_where_update ~scope_id)
          ~scalar:(fun _ -> false)
          other
  in
  match llsc with
  | Low_level.Local_scope { id; body; mint; _ } ->
      Store_from_scope
        {
          mint;
          peeled = Hash_set.mem ctx.peeled_scope_ids id.Low_level.scope_id;
          reads_target;
          has_where_update = has_where_update ~scope_id:id.Low_level.scope_id body;
        }
  | _ -> if reads_target > 0 then Store_rmw { reads_target } else Store_plain

let record_classified_store ctx ~tn ~reads llsc =
  if !(ctx.render_census_enabled) then
    let rendering = classify_set_store ctx ~tn ~reads llsc in
    record_store_render ctx tn ~reads rendering

(* gh-ocannl-2500: a guarded localized accumulator ({!Low_level.guarded_accum_scope}) must not write
   back an untouched cell. Returns [(id, flag_name)] so the [Set] arm declares [int flag_name = 0;],
   every update to [id] after its opening [Set_local] sets [flag_name = 1;], and the closing store
   runs only under [if (flag_name)]. *)
let guarded_accum_scope ~tn ~idcs (llsc : Low_level.scalar_t) =
  Option.map (Low_level.guarded_accum_scope ~tn ~idcs llsc) ~f:(fun id ->
      (id, derived_name acc_touched_derivation (Int.to_string id.Low_level.scope_id)))

exception Vectorization_declined

(* gh-ocannl-1473: the order the kernel's [traced_store] entries are emitted in -- parameters, the
   Metal pool-slot table, local declarations. First the entries the code touches, in the order it
   first touches them ({!Low_level.touched_tns_in_order}); then any it does not (only a kernel
   holding a [Staged_compilation] callback declares those) in node-creation order. Neither depends
   on hash-table traversal, whose order follows the nodes' uids: two fresh builds of one program
   mint different uids for the same nodes, and a traversal of the store listed them differently, so
   the two builds emitted different kernels (most visibly, Metal bound its pool slots in a different
   order). The second part's creation order is reproduced by a fresh build too, which constructs its
   nodes in the same order. *)
let store_order ~touched_tns ~(traced_store : Low_level.traced_store) =
  let touched = List.filter touched_tns ~f:(Hashtbl.mem traced_store) in
  let seen = Hash_set.of_list (module Tn) touched in
  let untouched =
    Hashtbl.keys traced_store
    |> List.filter ~f:(fun tn -> not (Hash_set.mem seen tn))
    |> List.sort ~compare:Tn.compare
  in
  (touched, untouched)

module C_syntax (Raw : C_syntax_config) = struct
  module B = struct
    include Raw

    (* gh-ocannl-2891: render a comparison or logical connective ({!Ops.Truth}) as a value of its
       node's compute precision wherever the dialect declares a conversion ({!truth_conversion}).
       Adapting [B.binop_syntax] at the functor entrance covers every call site -- [binop_expr],
       [gate_entries], [debug_float], [operand_conditionality_violations], [op_syntax_idents], and
       the reduction loops (which only receive {!Low_level.is_reduce_binop} today) -- with one rule
       instead of per-dialect copies. *)
    let binop_syntax prec op v1 v2 =
      let doc = Raw.binop_syntax prec op v1 v2 in
      match Ops.binop_integer_valuation op with
      | Truth -> wrap_conversion (Raw.truth_conversion prec) doc
      | _ -> doc
  end

  (* The rendering context and these two renderers do not depend on [B]; the functor's signature
     carries them for its callers. *)
  type nonrec render_ctx = render_ctx

  let doc_to_string = doc_to_string
  let vec_acc_fma = vec_acc_fma

  (* The backend's renderings must implement the operand-evaluation contract that
     [Low_level.affine_accesses] and both [Cost_model] walks read off {!Ops.binop_conditionality} /
     {!Ops.ternop_conditionality} -- checked here, once per functor application, rather than in a
     test, because the GPU backends' syntax configs are sealed inside their [Impl] modules and only
     reachable on the hardware that has them (gh-ocannl-582). A mismatch is an internal
     inconsistency, not a user error: fix the classifier or the rendering. *)
  let () =
    match
      operand_conditionality_violations ~ternop_syntax:B.ternop_syntax ~binop_syntax:B.binop_syntax
        ~select_blend_syntax:B.select_blend_syntax
    with
    | [] -> ()
    | violations ->
        invalid_arg
          ("C_syntax: operator renderings disagree with Ops.binop_conditionality / \
            Ops.ternop_conditionality:\n"
          ^ String.concat ~sep:"\n" violations)

  let serial_workgroup_lowering = not (has_workgroup_staging (module B))

  (* Identifiers a tensor node's code name must not take: what the backend declares reserved (the
     language's keywords, its builtins, its intrinsic globals) plus what its own operator rendering
     actually emits -- see {!op_syntax_idents} for why the second half has to be derived from [B]
     and not from the C spellings. *)
  let ident_blacklist =
    B.ident_blacklist
    @ op_syntax_idents ~ternop_syntax:B.ternop_syntax ~binop_syntax:B.binop_syntax
        ~unop_syntax:B.unop_syntax ~vec_unop_syntax:B.vec_unop_syntax
        ~convert_precision:B.convert_precision
    @ (if B.heap_local_arrays then heap_local_idents ~typ:(B.typ_of_prec Ops.single) else [])
    @ (if serial_workgroup_lowering then shared_poison_idents else [])
    (* A node declared under a predefined macro is expanded, not declared (gh-ocannl-1338). *)
    @ system_macro_idents

  (* A node's CODE name: what {!Tnode.t.code_name} records, debug output and routine log lines show,
     and scope locals ([v<scope>_<name>]) are spelled after. [ocannl_] is the emitter's own
     namespace: typedefs minted per lane count ([ocannl_vec<lanes><suffix>]), the partial-column
     staging names (gh-ocannl-1102), loop counters. A node label there takes the [n<id>_] form, so
     declarations in that namespace cannot shadow a kernel parameter. [tmma_] belongs to the
     register tile's fixed locals; trailing [__] also belongs to emitter temporaries, including the
     vectorized loops' counter names ([vget1__], [vset1__], ...; gh-ocannl-2012). So does a label in
     the implementation's reserved namespace ([__LINE__], [_Bool], a vendor's [__half]), where every
     compiler's predefined macros live: a declaration does not shadow a macro, so a node named after
     one never compiled (gh-ocannl-1525, gh-ocannl-1338). Loop indices and the names derived from
     them ([i<n>], [i<n>_chunk], ...) and the renderers' {!fixed_temporaries} are reserved too: a
     node labelled like one was shadowed by it, or read through it, and the kernel failed to compile
     (gh-ocannl-2103); the minter itself keeps its own [n<id>] namespace. *)
  (* Emitter temporaries (vectorized counters [vget1__]/[vset1__], barrier-serialization
     temporaries [wg_priv_*__]/[wg_loc_*__]/[wg_rnd_*__]) end in ["__"]. Shared by both the C
     identifier minter and the fallback store-source printer so no batch node can collide with a
     temporary introduced during codegen (gh-ocannl-2012, gh-ocannl-2855). *)
  let is_emitter_temp_ident name = String.is_suffix name ~suffix:"__"

  let get_code_ident =
    (* Scope locals spell [v<scope>_<node>]. A different node can carry precisely that label, so
       reserve the numeric prefix as well, without reserving ordinary labels starting [v]. *)
    let reserved name =
      implementation_reserved name || is_emitter_temp_ident name
      || Low_level.in_scope_local_namespace name
      || Indexing.in_symbol_ident_namespace name
      || List.mem fixed_temporaries name ~equal:String.equal
    in
    Low_level.get_ident_within_code ~no_dots:true ~blacklist:ident_blacklist
      ~reserved_prefixes:[ "ocannl_"; "tmma_" ] ~reserved
    @@ B.procs

  (* The identifier a node takes in the emitted kernel: its code name behind the dialect's
     {!C_syntax_config.node_ident_prefix} (gh-ocannl-1338). *)
  let get_ident tn = B.node_ident_prefix ^ get_code_ident tn

  (* gh-ocannl-2855: shared pure [%cd] store-source printer minted once over the whole batch
     [B.procs] with {!is_emitter_temp_ident} reserved so every segment — ordinary or
     barrier-serialized — keeps one identifier mapping for batch nodes and a disjoint namespace for
     [serialize_workgroup_barriers] temporaries. Kept as a per-functor-instance [ref] rather than a
     module-level [lazy] because [C_syntax] is instantiated per batch, not once per process. *)
  let batch_store_source : (Low_level.t -> string) option ref = ref None

  let get_batch_store_source () =
    match !batch_store_source with
    | Some pr -> pr
    | None ->
        let pr = Low_level.store_source_printer ~reserved:is_emitter_temp_ident B.procs in
        batch_store_source := Some pr;
        pr

  (* What a ROUTINE name must avoid: everything a node name must ({!ident_blacklist}) plus the
     standard-library functions and types the preludes' unconditional includes declare. The extra
     table applies here and not to node names because a routine definition takes FILE scope, where
     [void exp(...)] after [<math.h>] is a conflicting declaration, while a parameter or local named
     [exp] merely shadows it and is well-formed C (gh-ocannl-686 review round 1). *)
  let routine_ident_blacklist =
    (* [ident_blacklist] holds {!system_macro_idents} already. *)
    ident_blacklist @ c_stdlib_idents @ B.vendor_routine_idents

  let routine_ident_table = Hash_set.of_list (module String) routine_ident_blacklist

  (* For {!routine_name_probe}: the kernel-name harvest compiles a definition of this shape. *)
  let probe_kernel_definition name =
    B.main_kernel_prefix ^ " void " ^ name ^ "(" ^ B.buffer_prefix ^ "float *ocannl_probe_param"
    ^ B.buffer_suffix ~pos:0 ^ ") {}"

  let routine_floor_idents = ident_blacklist @ c_stdlib_idents

  (** [kernel_ident name] is [name] made safe to emit as a kernel function's C identifier
      (gh-ocannl-686).

      Routine names come from user-facing surfaces -- an {!Assignments.Block_comment} label, the
      [~name] argument of [Context.compile] and of the autotune drop-ins (gh-ocannl-669) -- and
      reached the emitted [void <name>(] unexamined. A name that happens to be a reserved word or a
      builtin therefore produced a source the backend's compiler rejects, and every backend reports
      that rejection as "this is a bug in OCANNL", naming a generated file rather than the name that
      caused it.

      Tensor nodes and scope locals need no equivalent: a node's code name is minted by
      {!Low_level.get_ident_within_code} with [ident_blacklist] pre-seeded, so a colliding label is
      forced into the disambiguated [n<id>_<label>] form. Scope locals use the reserved [v<scope>_]
      prefix. The [tmma_] / [ocannl_] prefixes and trailing [__] protect register-tile and
      vector-loop temporaries; GPU reduction locals are separated from node pointers by the
      dialect's [t_] prefix. Loop indices and the names derived from them, the renderers'
      {!fixed_temporaries} and the minter's own [n<id>] names are reserved too (gh-ocannl-2103).
      Routine names were the one identifier class entering the emitted source verbatim.

      The scheme is deterministic and, on a name that is already a safe C identifier, the identity
      -- so nothing about a non-colliding routine changes: not its emitted symbol, not its
      schedule-cache identity, not its generated-source goldens. On a colliding one:

      - characters C does not admit in an identifier become [_], and a name starting with a digit
        (or empty after that pass) gains a [k_] prefix, so the result is always well-formed;
      - a name in the implementation's reserved namespace ({!implementation_reserved}: [__x], [_X])
        gains a [k] prefix, which leaves that namespace for good (gh-ocannl-707);
      - a result still equal to a reserved word or builtin gains a [__] suffix, repeatedly until it
        is clear of {!routine_ident_blacklist} -- which terminates, the list being finite.

      The name a routine is KNOWN by is untouched: [Context.routine]'s [name] field, the [.cd] and
      [.ll] sources (written by {!Backends} before any backend sees the code), and the calibration
      rows all keep what the caller asked for. Only the C-family artifacts downstream of this
      function -- the emitted symbol, the [.c] / [.cu] / [.hip] / [.metal] source and what the
      backend looks the symbol up by -- carry the mangled spelling, and they carry it consistently.

      The table is {!routine_ident_blacklist}: everything the node names avoid ([ident_blacklist] --
      the language's keywords, C plus C++ for the GPU dialects, the backend's intrinsic globals, its
      builtins table's keys, and the names its own operator renderings emit) plus
      {!c_stdlib_idents}, the standard-library functions and types the preludes' unconditional
      includes declare, plus the backend's [vendor_routine_idents] -- what its vendor headers
      declare at file scope beyond that floor (gh-ocannl-707) -- all of which constrain a file-scope
      definition and not a parameter.

      Two things it deliberately does not do. Uniqueness {e among} the routines of one batch is not
      its business and never was -- two routines given the same name collide as duplicate C symbols
      with or without mangling. And it does not claim the vendor tables are complete: an SDK can
      declare a name after the table was harvested. A routine name that collides with one anyway
      fails in the vendor compiler, and {!Compile_driver} (or Metal's link-time compile) reports
      that failure as the NAME's, through {!attribute_routine_name_failure} -- not as the "bug in
      OCANNL" gh-ocannl-686 was about. *)
  let kernel_ident name =
    let sanitized =
      String.map name ~f:(fun c -> if Char.is_alphanum c || Char.equal c '_' then c else '_')
    in
    let sanitized =
      if String.is_empty sanitized || Char.is_digit sanitized.[0] then "k_" ^ sanitized
      else sanitized
    in
    let sanitized = if implementation_reserved sanitized then "k" ^ sanitized else sanitized in
    let rec avoid s = if Hash_set.mem routine_ident_table s then avoid (s ^ "__") else s in
    avoid sanitized

  let packed_lanes prec = B.vector_file.bytes / Ops.prec_in_bytes prec

  (* gh-ocannl-1338: this dialect's half of a {!routine_name_probe}; the backend supplies its
     prelude and compiler. *)
  let routine_name_probe ~prelude ~compile =
    let type_spellings =
      List.concat_map all_precs ~f:(fun prec ->
          if (not B.supports_f64) && Ops.equal_prec prec Ops.double then []
          else
            let widths =
              [ Ops.vec_unop_lanes prec; packed_lanes prec ]
              |> List.dedup_and_sort ~compare:Int.compare
            in
            B.typ_of_prec prec
            :: List.filter_map widths ~f:(fun length ->
                if length < 2 then None
                else dialect_probe (fun () -> B.vec_typ_of_prec ~length prec)))
    in
    {
      prelude;
      type_spellings;
      kernel_definition = probe_kernel_definition;
      compile;
      kernel_ident;
      routine_floor_idents;
      vendor_routine_idents = B.vendor_routine_idents;
    }

  (* {3 Storage precision vs. compute precision (gh-ocannl-517)}

     A [Low_level] precision is always a {e storage} precision: it comes off a tensor node, and
     names the element type of a buffer, a stack array, or a scope-local scalar. The precision an
     expression is {e rendered} at is a different thing -- it decides which operator spellings and
     which conversions appear -- and on backends without native narrow arithmetic the two diverge.
     [comp_prec] is the one-way map between them, and the rule is: declarations and buffer element
     types take the storage precision, rendered arithmetic takes [comp_prec] of it.

     A corollary (gh-ocannl-639): a reduction accumulator RESIDES at [acc_prec] across its whole
     reduction nest and narrows once at the store, in every rendering — virtual scopes
     ([scope_prec_of]), [try_vectorize_reduce]'s epilogue, [try_register_tile]'s C-tile, and the
     plain serial fallback ([try_localize_serial_reduce]) — so the effective accumulation width is
     the numerics policy's, never an artifact of which rendering or schedule ran. On the CPU
     backends [acc_prec] IS [comp_prec]; the GPU backends resolve accumulators wider than their
     (native, identity) compute precision where their tensor-unit triples do (gh-ocannl-663). *)

  let comp_prec = B.compute_prec
  let acc_prec = B.accum_prec

  (* Execution and runtime traces share the same integer-power spelling and exponent encoding. *)
  let integer_power_doc ~prec base_doc exponent : PPrint.document =
    let open PPrint in
    let pow_prec = match prec with Ops.Double_prec _ -> Ops.double | _ -> Ops.single in
    let prefix, suffix = B.convert_precision ~from:prec ~to_:pow_prec in
    let base_doc = string prefix ^^ base_doc ^^ string suffix in
    let lo, hi, shift, negative = integer_power_operands exponent in
    let name =
      if Ops.equal_prec pow_prec Ops.double then "ocannl_powi_f64" else "ocannl_powi_f32"
    in
    let call =
      string name
      ^^ parens
           (base_doc
           ^^ string (Printf.sprintf ", %LuU, %LuU, %d, %d" lo hi shift (if negative then 1 else 0))
           )
    in
    let prefix, suffix = B.convert_precision ~from:pow_prec ~to_:prec in
    group (string prefix ^^ call ^^ string suffix)

  let convert_doc ~from ~to_ doc =
    let pre, post = B.convert_precision ~from ~to_ in
    PPrint.(string pre ^^ doc ^^ string post)

  (* gh-ocannl-2868: decode a scalar condition whose compute precision is not directly testable in
     the dialect's truth contexts ([?:], [if], [!]) -- e.g., cc's software-encoded narrow floats
     (where [-0.0] carries a non-zero sign bit) or CUDA/HIP's fp8 struct (ambiguous conversion to
     [bool]). *)
  let condition_doc ~cond_prec doc =
    if B.condition_decodes_to_single cond_prec then convert_doc ~from:cond_prec ~to_:Ops.single doc
    else doc

  (* gh-ocannl-1622: blending needs a spelling at the compute precision and permission to evaluate
     every arm. Both the expression and the scope-order oracle use this decision. *)
  let blend_for ~serial_loop_kernel prec ~cond ~arms =
    if not (Ops.is_float prec) then None
    else
      match B.select_blend_syntax prec with
      | Some _
        when Backend_intf.equal_select_blend_policy (B.select_blend_policy ()) Blend_load_free
             && not (List.for_all arms ~f:(fun (arm, _) -> Low_level.select_arm_is_load_free arm))
        ->
          None
      | Some _
        when Backend_intf.equal_select_blend_policy (B.select_blend_policy ()) Blend_serial_loop
             && not serial_loop_kernel ->
          None
      | Some (Blend_over_locals _) when List.exists arms ~f:(fun (a, _) -> holds_nan_literal a) ->
          (* gh-ocannl-1695: the GPU dialects compile under no-NaNs fast math (HIP's [-ffast-math]),
             where a NaN literal bound to a local is the one NaN the optimizer can see, and a select
             of it is its to drop: blended, a masked attention's [where mask s NAN] came back finite
             on gfx1151 where the short-circuiting spelling kept the NaN rows (online_softmax,
             online_softmax_block). The mask fill keeps [?:]. *)
          None
      | Some blend when Low_level.speculable_select ~cond ~arms -> Some blend
      | _ -> None

  (* The expression of a ternary operator over its rendered operands at [prec], as {!binop_expr}. *)
  let ternop_expr ?(blend = true) ?(serial_loop_kernel = false) prec op ~v1 ~v2 ~v3 e1 e2 e3 =
    let open PPrint in
    let blend =
      match (op, blend) with
      | Ops.Where, true ->
          blend_for ~serial_loop_kernel prec ~cond:v1 ~arms:[ (v2, prec); (v3, prec) ]
      | _ -> None
    in
    match (op, blend) with
    | Ops.Where, Some (Blend_truth blend) ->
        (* The truth is the short-circuiting spelling's own test ([Ops.ternop_c_syntax]'s float
           arm), so a NaN condition still selects the then-arm. *)
        blend (parens e1 ^^ string " != 0.0") e2 e3
    | Ops.Where, Some (Blend_over_locals { decl; wrap }) ->
        Over_locals.blend_where ~wrap ~decl ~ternop_syntax:B.ternop_syntax prec e1 e2 e3
    | _ -> group (B.ternop_syntax prec op e1 e2 e3)

  (* The expression of a binary operator over its rendered operands [e1], [e2] at [prec]; [v1], [v2]
     are the operands themselves, which the select blend's speculability reads. *)
  let binop_expr ?(blend = true) ?(serial_loop_kernel = false) prec op ~v1 ~v2 e1 e2 =
    let open PPrint in
    let gate_blend () =
      if blend then blend_for ~serial_loop_kernel prec ~cond:v1 ~arms:[ (v2, prec) ] else None
    in
    (* Each truth is the short-circuiting spelling's own test, with the same typed zero. *)
    match op with
    | Ops.Relu_gate | Ops.Satur01_gate -> (
        let zero = string (Ops.c_float_literal prec "0.0") in
        match (op, gate_blend ()) with
        | Ops.Relu_gate, Some (Blend_truth blend) ->
            blend (parens e1 ^^ string " > " ^^ zero) e2 zero
        | _, Some (Blend_truth blend) ->
            let prefix, suffix = Ops.c_sat01_gate_condition in
            blend (string prefix ^^ e1 ^^ string suffix) e2 zero
        | _, Some (Blend_over_locals { decl; wrap }) ->
            Over_locals.blend_gate ~wrap ~decl ~binop_syntax:B.binop_syntax prec op e1 e2
        | _, None -> group (B.binop_syntax prec op e1 e2))
    | _ -> group (B.binop_syntax prec op e1 e2)

  (* gh-ocannl-2145: a short-circuiting gated operator ([Ops.Gated_second]: the gates, [&&], [||])
     evaluates its second operand only where its own test selects it. The definitions there that run
     under a [Where]'s condition keep that condition behind the operator's test -- that the second
     operand at [1] and at [0] give different results, spelled in the dialect's own syntax -- so the
     [Where]'s condition is never tested where the operator skipped it. Its other definitions still
     run ahead of the statement. *)
  let gate_entries prec op ~v1 ~first_prec ~d1 ~r1 e1 d2 =
    let payload () =
      let open PPrint in
      let lit c = string (B.constant_literal prec c) in
      let doc =
        parens (B.binop_syntax prec op e1 (lit 1.))
        ^^ string " != "
        ^^ parens (B.binop_syntax prec op e1 (lit 0.))
      in
      { doc; reads = r1 @ r1 }
    in
    Low_level.Scope_order.gate
      ~key:(Gate { op; prec; first = v1; first_prec })
      ~payload ~v1 ~cond_defs:d1 d2

  (* gh-ocannl-2213: whether a [Where] or a blendable gate at [prec] short-circuits -- the one
     decision [pp_scalar_op_at] renders by and {!scope_order_oracle} hands the scope emission
     order. *)
  let short_circuits ~serial_loop_kernel ~prec (node : Low_level.scalar_t) =
    match node with
    | Ternop (Ops.Where, (v1, _), (v2, _), (v3, _)) ->
        Option.is_none
          (blend_for ~serial_loop_kernel prec ~cond:v1 ~arms:[ (v2, prec); (v3, prec) ])
    | Binop ((Ops.Relu_gate | Ops.Satur01_gate), (v1, _), (v2, _)) ->
        Option.is_none (blend_for ~serial_loop_kernel prec ~cond:v1 ~arms:[ (v2, prec) ])
    | _ -> true

  let pp_scalar_op_at ~serial_loop_kernel ~operand ~capture_reads (prec : Ops.prec)
      (vcomp : Low_level.scalar_t) : local_def list * PPrint.document =
    let open PPrint in
    match vcomp with
    | Ternop (Ops.FMA, _, _, _) when not (Ops.is_float prec) ->
        (* gh-ocannl-873: hand-built low-level IR can bypass the simplifier's float-only FMA rewrite
           guard. Reject it at the shared C-family scalar-emission seam before a backend's syntax
           table can turn integer arithmetic into [fma]/[fmaf]. The explicit SIMD and MMA renderings
           are already gated by [vector_prec_ok], and the packed lanes rendered through here by
           [packed_prec_ok], both of which admit only float-capable compute precisions. *)
        invalid_arg
          (Printf.sprintf "C_syntax.pp_scalar: FMA requires floating-point precision, got %s"
             (Ops.prec_string prec))
    | Ternop (op, (v1, v1_prec), (v2, v2_prec), (v3, v3_prec)) ->
        let ps =
          Low_level.operand_eval_precisions ~eval:prec (Ops.Ternop op)
            (Array.map [| v1_prec; v2_prec; v3_prec |] ~f:comp_prec)
        in
        let (d1, e1), r1 =
          match op with
          | Ops.Where when short_circuits ~serial_loop_kernel ~prec vcomp ->
              capture_reads (fun () -> operand ps.(0) v1)
          | _ -> (operand ps.(0) v1, [])
        in
        let e1 = match op with Ops.Where -> condition_doc ~cond_prec:ps.(0) e1 | _ -> e1 in
        let d2, e2 = operand ps.(1) v2 in
        let d3, e3 = operand ps.(2) v3 in
        (* gh-ocannl-2145: a short-circuiting select's arm definitions run under its condition; a
           blend evaluates both arms, so they stay with the condition's. *)
        let defs =
          match op with
          | Ops.Where when short_circuits ~serial_loop_kernel ~prec vcomp ->
              d1
              @ guard_arms ~cond:{ doc = e1; reads = r1 } ~cond_prec:ps.(0) ~v1 ~cond_defs:d1 d2 d3
          | _ -> List.concat [ d1; d2; d3 ]
        in
        let expr = ternop_expr ~serial_loop_kernel prec op ~v1 ~v2 ~v3 e1 e2 e3 in
        (defs, expr)
    | Binop (Ops.ToPowOf, (base, _), (Constant exponent, _))
      when Ops.is_float prec && Float.is_finite exponent && Float.is_integer exponent ->
        let defs, base_doc = operand prec base in
        (defs, integer_power_doc ~prec base_doc exponent)
    | Binop (op, (v1, v1_prec), (v2, v2_prec)) -> (
        match Ops.binop_conditionality op with
        (* A projection emits its selected operand alone: the operator has no spelling of its own
           (every backend's [binop_syntax] rejects one), and the discarded operand is not rendered
           at all -- which is what lets [Low_level.affine_accesses] and [Cost_model] drop it. *)
        | Ops.Only_first -> operand prec v1
        | Ops.Only_second -> operand prec v2
        | Ops.Both_operands | Ops.Gated_second ->
            let ps =
              Low_level.operand_eval_precisions ~eval:prec (Ops.Binop op)
                (Array.map [| v1_prec; v2_prec |] ~f:comp_prec)
            in
            let gated =
              match Ops.binop_conditionality op with
              | Ops.Gated_second -> short_circuits ~serial_loop_kernel ~prec vcomp
              | _ -> false
            in
            let (d1, e1), r1 =
              if gated then capture_reads (fun () -> operand ps.(0) v1) else (operand ps.(0) v1, [])
            in
            let d2, e2 = operand ps.(1) v2 in
            let defs =
              if gated then d1 @ gate_entries prec op ~v1 ~first_prec:ps.(0) ~d1 ~r1 e1 d2
              else d1 @ d2
            in
            let expr = binop_expr ~serial_loop_kernel prec op ~v1 ~v2 e1 e2 in
            (defs, expr))
    | Unop (op, (v, v_prec)) ->
        let ps =
          Low_level.operand_eval_precisions ~eval:prec (Ops.Unop op) [| comp_prec v_prec |]
        in
        let defs, expr_v = operand ps.(0) v in
        let expr = group (B.unop_syntax prec op expr_v) in
        (defs, expr)
    | Local_scope _ | Get_local _ | Get_merge_buffer _ | Get _ | Get_dynamic _ | Round_read _
    | Constant _ | Constant_bits _ | Embed_index _ ->
        invalid_arg "C_syntax.pp_scalar_op: not an operator node"

  (* gh-ocannl-1785: the float precision a float-valued subexpression at an integer compute
     precision is computed in -- C's [double], what cc's [sin()] and [fmin()] compute in, where the
     backend has it; [single] on Metal. *)
  let int_math_prec = if B.supports_f64 then Ops.double else Ops.single

  (* gh-ocannl-1785: an operator at an integer compute precision [p]. The expression is typed
     [int_math_prec] exactly when {!Low_level.float_valued} says the value is float-valued, and is
     otherwise what the integer tables render. A float-valued subexpression is computed in float --
     a real-valued operator at [int_math_prec], an operator following a float-valued operand there
     too, its integer operands converted up -- and converted to [p] once: by the caller
     ([pp_scalar_op], at the store or scope holding it), or at a [Mod] operand, the one operator
     whose integer spelling takes integers only. A comparison of a float-valued operand compares in
     float and yields an integer truth; a [Where] condition keeps its own type, as in C. A select
     short-circuits, as at any integer compute precision: the blend is decided per compute precision
     ([blend_for]), and this one is an integer. An operator with no float-valued operand renders
     through the integer tables as it always did, so the integer tables only ever meet integer
     operands. *)
  let rec integer_op ~operand ~capture_reads p (vcomp : Low_level.scalar_t) :
      local_def list * PPrint.document =
    let f = int_math_prec in
    let fv = Low_level.float_valued in
    let is_op : Low_level.scalar_t -> bool = function
      | Unop _ | Binop _ | Ternop _ -> true
      | _ -> false
    in
    (* A homogeneous operand at [p], left unconverted: typed [f] exactly when it is float-valued. *)
    let sub v = if is_op v then integer_op ~operand ~capture_reads p v else operand p v in
    let widen v =
      let d, e = sub v in
      if fv v then (d, e) else (d, convert_doc ~from:p ~to_:f e)
    in
    let narrow v =
      let d, e = sub v in
      if fv v then (d, convert_doc ~from:f ~to_:p e) else (d, e)
    in
    let table () = pp_scalar_op_at ~serial_loop_kernel:false ~operand ~capture_reads p vcomp in
    match vcomp with
    | Unop (op, (v, _)) -> (
        match Ops.unop_integer_valuation op with
        | Real_valued ->
            let d, e = widen v in
            (d, PPrint.group (B.unop_syntax f op e))
        | Follows_operands when fv v ->
            let d, e = sub v in
            (d, PPrint.group (B.unop_syntax f op e))
        | Truth when fv v ->
            let d, e = sub v in
            (d, convert_doc ~from:f ~to_:p (PPrint.group (B.unop_syntax f op e)))
        | Follows_operands | Truth | Integer_only | Projection | Integer_table -> table ())
    | Binop (op, (v1, _), (v2, _)) -> (
        let any = fv v1 || fv v2 in
        let both ~at render =
          let gated =
            match Ops.binop_conditionality op with Ops.Gated_second -> true | _ -> false
          in
          let (d1, e1), r1 =
            if gated then capture_reads (fun () -> render v1) else (render v1, [])
          in
          let d2, e2 = render v2 in
          if gated then (d1 @ gate_entries at op ~v1 ~first_prec:p ~d1 ~r1 e1 d2, e1, e2)
          else (d1 @ d2, e1, e2)
        in
        match Ops.binop_integer_valuation op with
        | Real_valued ->
            let defs, e1, e2 = both ~at:f widen in
            (defs, binop_expr ~blend:false f op ~v1 ~v2 e1 e2)
        | Follows_operands when any ->
            let defs, e1, e2 = both ~at:f widen in
            (defs, binop_expr ~blend:false f op ~v1 ~v2 e1 e2)
        | Truth when any ->
            let defs, e1, e2 = both ~at:f widen in
            (defs, convert_doc ~from:f ~to_:p (binop_expr ~blend:false f op ~v1 ~v2 e1 e2))
        | Integer_only when any ->
            let defs, e1, e2 = both ~at:p narrow in
            (defs, binop_expr p op ~v1 ~v2 e1 e2)
        | Projection -> (
            match Ops.binop_conditionality op with
            | Ops.Only_first -> sub v1
            | Ops.Only_second -> sub v2
            | Ops.Both_operands | Ops.Gated_second -> table ())
        | Follows_operands | Truth | Integer_only | Integer_table -> table ())
    | Ternop (op, (v1, v1_prec), (v2, _), (v3, _)) -> (
        match (Ops.ternop_integer_valuation op, op) with
        | Follows_operands, Ops.Where ->
            (* The condition at its own precision, unconverted: C tests a float-valued condition
               against zero as it stands. *)
            let v1_prec = comp_prec v1_prec in
            let (d1, e1), r1 =
              capture_reads (fun () ->
                  if Ops.is_integer v1_prec && is_op v1 then
                    integer_op ~operand ~capture_reads v1_prec v1
                  else operand v1_prec v1)
            in
            let unconverted = Ops.is_integer v1_prec && is_op v1 && fv v1 in
            let e1 = if unconverted then e1 else condition_doc ~cond_prec:v1_prec e1 in
            let arms_prec, render = if fv v2 || fv v3 then (f, widen) else (p, sub) in
            let d2, e2 = render v2 in
            let d3, e3 = render v3 in
            (* A select at an integer precision short-circuits (gh-ocannl-2145). *)
            ( d1
              @ guard_arms ~unconverted ~cond:{ doc = e1; reads = r1 } ~cond_prec:v1_prec ~v1
                  ~cond_defs:d1 d2 d3,
              ternop_expr ~blend:false arms_prec op ~v1 ~v2 ~v3 e1 e2 e3 )
        | Follows_operands, _ when fv v1 || fv v2 || fv v3 ->
            let d1, e1 = widen v1 in
            let d2, e2 = widen v2 in
            let d3, e3 = widen v3 in
            (List.concat [ d1; d2; d3 ], ternop_expr ~blend:false f op ~v1 ~v2 ~v3 e1 e2 e3)
        | (Real_valued | Follows_operands | Truth | Integer_only | Projection | Integer_table), _ ->
            table ())
    | Local_scope _ | Get_local _ | Get_merge_buffer _ | Get _ | Get_dynamic _ | Round_read _
    | Constant _ | Constant_bits _ | Embed_index _ ->
        invalid_arg "C_syntax.pp_scalar_op: not an operator node"

  (* The operator arms of [pp_scalar], shared with the packed path's per-lane renderer
     ([try_vectorize]'s [lane_expr], gh-ocannl-1295) so that a packed lane cannot render an operator
     differently from the serial loop around it: [operand p v] renders an operand [v] at precision
     [p], returning its local definitions with its value expression. [pp_scalar] passes itself;
     [lane_expr] passes a renderer of pack lanes, after declining the operators whose operands it
     cannot render per lane. At an integer compute precision the arms go through {!integer_op},
     converting a float-valued result to the precision once, here. *)
  let pp_scalar_op ~serial_loop_kernel ?(capture_reads = fun f -> (f (), [])) ~operand
      (prec : Ops.prec) (vcomp : Low_level.scalar_t) : local_def list * PPrint.document =
    if Ops.is_integer prec then
      let defs, doc = integer_op ~operand ~capture_reads prec vcomp in
      if Low_level.float_valued vcomp then (defs, convert_doc ~from:int_math_prec ~to_:prec doc)
      else (defs, doc)
    else pp_scalar_op_at ~serial_loop_kernel ~operand ~capture_reads prec vcomp

  (* The signature's coupling contract: an accumulator resides at least as wide as the arithmetic
     that feeds it. The failure mode this catches is an [include]-time stale pairing — a backend
     overriding [compute_prec] without restating [accum_prec] keeps the default bound to the
     PRE-override compute precision, which would silently narrow every reduction accumulator. *)
  let () =
    List.iter [ Ops.half; Ops.bfloat16; Ops.fp8; Ops.single; Ops.double ] ~f:(fun p ->
        if Ops.prec_in_bytes (acc_prec p) < Ops.prec_in_bytes (comp_prec p) then
          invalid_arg
            (Printf.sprintf
               "C_syntax: accum_prec (%s) resolves narrower than compute_prec (%s) for storage %s \
                — accum_prec must be overridden together with compute_prec"
               (Ops.prec_string (acc_prec p))
               (Ops.prec_string (comp_prec p))
               (Ops.prec_string p)))

  (* The precision a [Set]/[Set_dynamic] value expression renders at, and the conversion wrapping it
     back to the target's storage precision (empty when they coincide). *)
  let store_precs ~store_prec llsc =
    let prec = Low_level.rendered_store_prec ~comp_prec ~store_prec llsc in
    (prec, B.convert_precision ~from:prec ~to_:store_prec)

  let census = scope_census B.procs

  (** One rendering owns every mutable traversal cell. Backend/procedure-family analyses above are
      immutable; codegen-minted accumulator scopes are copied into this context. *)

  let scope_prec_in ~accum_scope_ids (id : Low_level.scope_id) =
    let p = Lazy.force id.tn.Tn.storage_prec in
    if
      Hash_set.mem census.rng id || Hash_set.mem census.carried id
      || Hash_set.mem census.narrowing id
    then p
    else if Hash_set.mem accum_scope_ids id.scope_id then acc_prec p
    else comp_prec p

  let scope_prec_of ctx id = scope_prec_in ~accum_scope_ids:ctx.accum_scope_ids id

  (* The precision a [Set_local]'s value renders at, given the precision its local is declared at.
     The reasons are at [pp_ll]'s [Set_local] arm. *)
  let set_local_value_prec ~scope_prec (id : Low_level.scope_id) value =
    let storage = Lazy.force id.tn.Tn.storage_prec in
    if
      Low_level.scalar_reads_scope ~id value
      || Hash_set.mem census.rng id || Hash_set.mem census.narrowing id
    then scope_prec
    else if Low_level.narrowing_read ~scope_prec:storage value then storage
    else comp_prec storage

  (* gh-ocannl-1887: collapse a kept scope where the backend's compute precision makes the collapse
     exact. [simplify_llc] keeps a scope it cannot prove exact without knowing the numerics, which
     lowered code must not depend on (gh-ocannl-568), and the explicit-SIMD renderings then decline
     the loop holding it. Rendered, a kept scope is [T_R v = conv(V->R)(e@V); ... conv(R->S)(v)]:
     [R] the local's precision, [V] the one its value renders at, [S] the slot's. Where the three
     coincide the expression is the same text and both conversions are identities, so only a C local
     goes, wherever the text's C type is [R] ({!Low_level.typed_at}). Cc's default then collapses an
     f16 scope over arithmetic in an f32 slot ([R] is f32 there: gh-ocannl-517 computes it wide on
     purpose), and a backend computing f16 at f16 collapses a cast in a real f16 slot, though
     [vec_expr] still declines a load at another width. A cast's [R] and [V] are both its storage
     precision (gh-ocannl-1956), so at the root of a store of that precision it collapses into the
     materialized copy it is. Anywhere wider, a wide-compute backend's narrow operators included, it
     stays: that rounding is the cast (gh-ocannl-1866), though a plain load's never gets here, being
     a {!Low_level.Round_read} by now (gh-ocannl-1975). An integer scope stays too: [compute_prec]
     is the identity there, so render time knows nothing [Low_level.integer_scope_exact] did not.

     This is a pass, not an arm of [pp_scalar], because everything that pattern-matches a statement
     has to read the same tree: [scalar_mentions], [no_written_reads], [store_precs],
     [has_accumulation], [decide_accum_width], [blend_for]. Nothing else may be read off it: the
     caller's [Low_level.optimized] and the [.ll] output keep the scope. Exact means bitwise under
     the compile's contraction licence, as every same-precision collapse in [simplify_llc] is: an
     unpinned compile may fuse a collapsed [c + a * b] where a local would have kept two roundings
     ({!C_syntax_config.compiler_contraction_off}).

     [slot] is the precision [pp_scalar] would be asked for, followed only through positions whose
     answer is certain; every other position just keeps its scopes. That covers the operands
     [Ops.is_homogeneous_prec_*] sends to the operator's own precision, as [pp_scalar_op_at] does,
     and a [Where]'s arms, at a float precision: an operator at an integer precision goes through
     [integer_op].

     Why each refusal: a draw renders at the store holding it, and [mentions_rng_conversion] stops
     at a scope, so a collapsed one can change the statement's [store_precs]. A scope with a
     [Get_local] reader is shared, a scan's carried state among them ([census.get_local_reads]). *)
  let exact_scope_collapse ~slot (id : Low_level.scope_id) value =
    let scope_prec = scope_prec_in ~accum_scope_ids:census.accum id in
    Ops.is_float scope_prec && Ops.equal_prec scope_prec slot
    && Ops.equal_prec scope_prec (set_local_value_prec ~scope_prec id value)
    && (not (Hash_set.mem census.rng id))
    && (not (Hash_set.mem census.get_local_reads id))
    && Low_level.typed_at ~prec:scope_prec value

  let collapse_exact_scopes (llc : Low_level.t) : Low_level.t =
    let single_assignment id (body : Low_level.t) =
      match body with
      | Set_local (id', value) when Low_level.equal_scope_id id id' -> Some value
      | _ -> None
    in
    let rec scalar ~slot (sc : Low_level.scalar_t) : Low_level.scalar_t =
      let arg ((v, ann) : Low_level.scalar_arg) : Low_level.scalar_arg = (scalar ~slot v, ann) in
      let in_float = Ops.is_float slot in
      match sc with
      | Local_scope ({ id; body; _ } as scope) -> (
          match single_assignment id body with
          | Some value when exact_scope_collapse ~slot id value -> scalar ~slot value
          | _ -> Local_scope { scope with body = stmt body })
      | Unop (op, a) when in_float && Ops.is_homogeneous_prec_unop op -> Unop (op, arg a)
      | Binop (op, a, b) when in_float && Ops.is_homogeneous_prec_binop op ->
          let a = arg a in
          Binop (op, a, arg b)
      | Ternop (op, a, b, c) when in_float && Ops.is_homogeneous_prec_ternop op ->
          let a = arg a in
          let b = arg b in
          Ternop (op, a, b, arg c)
      | Ternop (Ops.Where, cond, a, b) when in_float ->
          let a = arg a in
          Ternop (Ops.Where, cond, a, arg b)
      | Unop _ | Binop _ | Ternop _ | Get _ | Get_local _ | Get_dynamic _ | Get_merge_buffer _
      | Round_read _ | Constant _ | Constant_bits _ | Embed_index _ ->
          sc
    (* A value at the root of a [Set]: collapsing it can change [store_precs]'s answer, so it is
       judged at the answer for what would take its place. [x16 = Scope f32 { read f64 }] rounds
       twice kept and once collapsed, while [x16 = Scope f32 { a * b }] renders the same. *)
    and stored ~store_prec (sc : Low_level.scalar_t) : Low_level.scalar_t =
      let slot_of v = fst (store_precs ~store_prec v) in
      match sc with
      | Local_scope { id; body; _ } -> (
          match single_assignment id body with
          | Some value when exact_scope_collapse ~slot:(slot_of value) id value ->
              stored ~store_prec value
          | _ -> scalar ~slot:(slot_of sc) sc)
      | _ -> scalar ~slot:(slot_of sc) sc
    and stmt (c : Low_level.t) : Low_level.t =
      match c with
      | Set ({ tn; idcs; llsc; _ } as set) ->
          let store_prec = Lazy.force tn.Tn.storage_prec in
          (* A recognized update can render at the accumulator's residency instead
             ([decide_accum_width]). Where that differs the slot is not known here, and a cast read
             at the wider one would go unrounded. And it holds the accumulator across the level, so
             a collapse must not make one: [out = Scope { out + x }] narrows every iteration, and
             collapsed it would localize and narrow once. [accum_update_parts] is the one
             classification reading operand positions, which a collapse moves; a read's own
             predicates ([scalar_reads_scope], [scalar_mentions_tn ~merge_buffer:false]) descend
             into scopes. *)
          let updates v = Option.is_some (Low_level.accum_update_parts ~tn ~idcs v) in
          let collapsed = stored ~store_prec llsc in
          if
            (updates llsc && not (Ops.equal_prec (acc_prec store_prec) (comp_prec store_prec)))
            || not (Bool.equal (updates llsc) (updates collapsed))
          then c
          else Set { set with llsc = collapsed }
      | Set_local (id, value) ->
          let scope_prec = scope_prec_in ~accum_scope_ids:census.accum id in
          Set_local (id, scalar ~slot:(set_local_value_prec ~scope_prec id value) value)
      | Set_dynamic _ | Set_from_vec _ | Tile_mma _ -> c
      (* Statement bodies only: a scan's carried inits and a guard's condition are kept. *)
      | Seq _ | For_loop _ | Scan_loop _ | If _ | Noop | Comment _ | Staged_compilation _
      | Zero_out _ | Declare_local _ | Workgroup_barrier ->
          Low_level.map_stmt_bodies ~stmt c
    in
    stmt llc

  (* The emitted name of a scope local. One definition, so that the volatility census below names
     the same identifier the declaration carries rather than a second spelling of the convention. *)
  let scope_local_ident (id : Low_level.scope_id) =
    Low_level.scope_local_name ~node:(get_code_ident id.tn) id

  (* The Metal compiler bug also reaches the localized spelling of a scalar accumulation
     (gh-ocannl-731): instead of a device-memory RMW, the loop updates a scope local and stores it
     once. Shader validation hides both manifestations. The accumulator stays register-resident;
     [Set_local] below confines the workaround to expression-level casts on the accumulating loop's
     device reads (gh-ocannl-820). The decision is censused on EVERY backend (gh-ocannl-782) — an
     accumulation left plain because the backend asks for nothing is exactly what a residency
     investigation wants to see, and the classification it needs was computed for the precision
     decision anyway. *)
  let scope_decl_type ctx (id : Low_level.scope_id) = B.typ_of_prec ((scope_prec_of ctx) id)

  (* See {!C_syntax_config.volatile_serial_accumulation}: identify a per-iteration device-memory
     read-modify-write whose target address can repeat across an enclosing serial loop — for [Set],
     all indices free of some enclosing serial loop; for [Set_dynamic], all static axes (axes other
     than [dyn_axis]) free of some enclosing serial loop, and [dyn_value] not provably injective in
     that loop symbol alone (an [Embed_index] of [Iterator s] or a single-symbol [Affine] over [s]
     visits distinct cells per iteration, while data-dependent or multi-symbol selectors can
     repeat). Like {!Low_level.is_accumulating_write}, only the stored value [llsc] decides whether
     the write is a read-modify-write. *)
  let rmw_volatile_reads ctx ?dyn_axis ?dyn_value ~tn ~idcs llsc =
    let dyn_selector_injective_in s =
      match dyn_value with
      | Some (Low_level.Embed_index (Indexing.Iterator s')) -> Indexing.equal_symbol s s'
      | Some (Low_level.Embed_index (Indexing.Affine { symbols = [ (c, s') ]; _ })) ->
          c <> 0 && Indexing.equal_symbol s s'
      | _ -> false
    in
    B.volatile_serial_accumulation
    && List.exists !(ctx.serial_loop_stack) ~f:(fun s ->
        not
          (Array.existsi idcs ~f:(fun ax idx ->
               match dyn_axis with
               | Some d when ax = d -> dyn_selector_injective_in s
               | _ -> Indexing.axis_index_mentions_symbol s idx)))
    (* Only kernel-parameter-derived device pointers: routine-local scratch is declared as a plain
       local array (not address-castable, and compiler-visible anyway). *)
    && Tn.Placements.is_materialized_force ctx.current_placements tn
         (Site "433:rmw-volatile-pointer")
    &&
    let rec reads_tn (llsc : Low_level.scalar_t) =
      match llsc with
      | Low_level.Get (tn2, _) -> Tn.equal tn tn2
      | Get_dynamic { tn = tn2; dyn_value = v, _; _ } -> Tn.equal tn tn2 || reads_tn v
      | other -> Low_level.exists_scalar_children ~stmt:body_reads_tn ~scalar:reads_tn other
    and body_reads_tn (body : Low_level.t) =
      match body with
      (* [Tile_mma.fallback] is not entered. *)
      | Low_level.Tile_mma _ -> false
      | other -> Low_level.exists_stmt_children ~stmt:body_reads_tn ~scalar:reads_tn other
    in
    reads_tn llsc

  (* Accumulator locals and device-memory RMWs whose updates are controlled by a statement subtree.
     A materialized read in an [If] condition around [Set_local (id, id + constant)] or a serial
     [Set]/[Set_dynamic] RMW is part of the accumulating loop, so it needs the same expression-level
     cast as reads in the update itself. Walk nested scalar scopes too: an [If] can control a
     statement whose value owns the accumulator. For RMWs, [rmw_volatile_reads] tests against
     [ctx.serial_loop_stack] at the [If] itself, so a guard outside the repeating serial loop stays
     plain. *)
  let controlled_accumulation_targets ctx body =
    let seen = Hash_set.create (module Int) in
    let ids = ref [] in
    let has_rmw = ref false in
    let add (id : Low_level.scope_id) value =
      if
        Hash_set.mem ctx.accum_scope_ids id.scope_id
        && Option.is_some (Low_level.accum_local_update_op ~id value)
        && not (Hash_set.mem seen id.scope_id)
      then begin
        Hash_set.add seen id.scope_id;
        ids := id.scope_id :: !ids
      end
    in
    let rec scalar () (llsc : Low_level.scalar_t) =
      Low_level.fold_scalar_children ~stmt ~scalar ~init:() llsc
    and stmt () (llc : Low_level.t) =
      match llc with
      | Low_level.Scan_loop { carried; body; _ } ->
          List.iter carried ~f:(fun c -> List.iter (scan_implicit_set_locals c) ~f:(stmt ()));
          stmt () body
      | Set_local (id, value) ->
          add id value;
          scalar () value
      | Set { tn; idcs; llsc; _ } ->
          if rmw_volatile_reads ctx ~tn ~idcs llsc then has_rmw := true;
          scalar () llsc
      | Set_dynamic { tn; idcs; dyn_axis; dyn_value = value, _; llsc; _ } ->
          if rmw_volatile_reads ctx ~dyn_axis ~dyn_value:value ~tn ~idcs llsc then has_rmw := true;
          scalar () value;
          scalar () llsc
      | other -> Low_level.fold_stmt_children ~stmt ~scalar ~init:() other
    in
    stmt () body;
    (List.rev !ids, !has_rmw)

  let pp_device_read_ptr ctx tn ident_doc =
    let open PPrint in
    if
      !(ctx.volatile_accumulation_reads)
      && Tn.Placements.is_materialized_force ctx.current_placements tn
           (Site "820:volatile-accumulation-read")
    then begin
      (record_volatile_read ctx) ();
      let typ =
        "(" ^ B.buffer_prefix ^ "volatile " ^ B.typ_of_prec (Lazy.force tn.Tn.storage_prec) ^ "*)"
      in
      parens (string typ ^^ ident_doc)
    end
    else ident_doc

  (* The prelude assembly for this dialect's parameter guards and result-type probes. *)
  let prepend_builtins_to_text =
    prepend_builtins_to_text ~builtin_param_guards:B.builtin_param_guards
      ~result_type_probes:B.result_type_probes

  let filter_and_prepend_builtins ?conditional_includes ~routine_names ~includes ~builtins ~proc_doc
      () =
    prepend_builtins_to_text ?conditional_includes ~routine_names ~includes ~builtins
      ~doc_string:(render_doc proc_doc) ()

  (* The conversion specification and the arguments for one value of precision [prec] in a log
     statement. A [uint4x32] value prints its four lanes as [%u], everything else as a number: with
     [%g] under {!C_syntax_config.full_printf_support}, else scaled by 1000 to an integer. [guard]
     (see {!debug_float}) wraps each argument that dereferences memory -- per lane for [uint4x32],
     since [(g ? v : 0)] does not typecheck for a struct [v]. Narrow floats ([half], [bfloat16],
     [fp8]) widen to [float] through the backend's own conversion before guarding and before that
     scaling: on CUDA/HIP their class types make [(g ? v : 0)] and [(int)(v * 1000.0)] ambiguous
     under nvrtc/hiprtc and cannot cross variadic [%g], while on C/Metal backends their software
     storage types would log raw bit integers (gh-ocannl-2472). *)
  let log_value_spec (prec : Ops.prec) =
    match prec with
    | Uint4x32_prec _ -> "<%u,%u,%u,%u>"
    | _ -> if B.full_printf_support then "%g" else "%de-3"

  let styled_log_arg doc =
    if B.full_printf_support then doc
    else
      let open PPrint in
      string "(int)(" ^^ doc ^^ string " * 1000.0)"

  let log_value_args ?guard (prec : Ops.prec) doc =
    let open PPrint in
    let guarded d =
      match guard with None -> d | Some g -> parens (g ^^ string " ? " ^^ d ^^ string " : 0")
    in
    match prec with
    | Uint4x32_prec _ -> List.init 4 ~f:(fun lane -> guarded (B.uint4x32_log_lane doc lane))
    | Half_prec _ | Bfloat16_prec _ | Fp8_prec _ ->
        let widened = wrap_conversion (B.convert_precision ~from:prec ~to_:Ops.single) doc in
        [ styled_log_arg (guarded widened) ]
    | _ -> [ styled_log_arg (guarded doc) ]

  (* Resolved once per renderer instantiation rather than per emitted log statement, matching the
     per-compile config resolution cost [Pure_C_config] previously paid. *)
  let for_log_trace_tree =
    Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files"

  (* One routine-log statement, through the backend's {!C_syntax_config.log_channel}.
     [base_message_literal] is a printf format, so text spliced into it goes through
     {!log_literal}. *)
  let log_statement ~base_message_literal args_docs =
    let open PPrint in
    let format_args args =
      if List.is_empty args then empty
      else comma ^^ nest 4 (break 1 ^^ separate (comma ^^ break 1) args)
    in
    let escaped = escape_log_newlines ~for_log_trace_tree B.log_channel base_message_literal in
    match B.log_channel with
    | Log_file { param_name; _ } ->
        string ("if (" ^ param_name ^ " && log_file) ")
        ^^ group
             (string "fprintf(log_file, "
             ^^ dquotes (string escaped)
             ^^ format_args args_docs ^^ rparen ^^ semi)
    | Log_id { param_name; _ } ->
        let fmt = !Utils.captured_log_prefix ^ "%d: " ^ escaped in
        let all_args = string param_name :: args_docs in
        group (string "printf(" ^^ dquotes (string fmt) ^^ format_args all_args ^^ rparen ^^ semi)
    | Log_os { object_name } ->
        let base_doc = dquotes (string escaped) in
        if List.is_empty args_docs then
          string object_name ^^ string ".log_debug(" ^^ base_doc ^^ rparen ^^ semi
        else
          group
            (string object_name ^^ string ".log_debug(" ^^ base_doc ^^ format_args args_docs
           ^^ rparen ^^ semi)

  (* The per-iteration trace line of loop index [i]. [For_loop] and [Scan_loop] bodies both open
     with it, index width included, so the two loop kinds' traces read side by side. *)
  let index_trace i =
    let spec, arg_doc = B.log_index_arg (pp_symbol i) in
    log_statement
      ~base_message_literal:(Printf.sprintf "index %s = %s\n" (symbol_ident i) spec)
      [ arg_doc ]

  (* A store's trace: its source comment line, then its value lines, then -- where the routine
     writes the log to a file it opened itself -- a flush. *)
  let store_trace ~comment value_logs =
    let open PPrint in
    log_statement ~base_message_literal:comment []
    ^^ hardline ^^ separate hardline value_logs ^^ hardline
    ^^
    match B.log_channel with
    | Log_file _ -> string "fflush(log_file);"
    | Log_id _ | Log_os _ -> empty

  (* gh-ocannl-2213: the backend facts the scope emission order reads, for [Access_fold]'s [Emitted]
     mode ({!Low_level.Scope_order.emission}): this functor's own select decision and precisions,
     and the precision each rendering unit's scalars render at in [pp_ll] -- before rendering, with
     the procedure family's accumulator census. *)
  let scope_order_oracle ~serial_loop_kernel : Low_level.Scope_order.oracle =
    let store llsc (tn : Tn.t) = fst (store_precs ~store_prec:(Lazy.force tn.storage_prec) llsc) in
    {
      short_circuits = short_circuits ~serial_loop_kernel;
      comp_prec;
      int_math_prec;
      root_precs =
        (function
        | Low_level.Set { tn; llsc; _ } -> [ store llsc tn ]
        | Set_dynamic { tn; dyn_value = _, iprec; llsc; _ } -> [ iprec; store llsc tn ]
        | Set_from_vec { tn; vec_unop; arg = _, arg_prec; _ } ->
            [
              (if Ops.is_homogeneous_prec_vec_unop vec_unop then Lazy.force tn.storage_prec
               else arg_prec);
            ]
        | Set_local (id, value) ->
            [
              set_local_value_prec
                ~scope_prec:(scope_prec_in ~accum_scope_ids:census.accum id)
                id value;
            ]
        | If { cond = _, cprec; _ } -> [ comp_prec cprec ]
        | Noop | Comment _ | Staged_compilation _ | Seq _ | For_loop _ | Scan_loop _ | Zero_out _
        | Declare_local _ | Workgroup_barrier | Tile_mma _ ->
            []);
    }

  (* gh-ocannl-2213: the scope emission order the renderer renders ([plan], of the entries
     [pp_scalar] collected) is the one {!scope_order_oracle} derives from the IR, for the statement
     [stmt] (when the rendering is [pp_ll]'s own) with scalars [roots] at their rendered precisions:
     what [Access_fold]'s [Emitted] mode walks is checked against what renders, on every statement
     with definitions. A mismatch is an internal inconsistency: fix the derivation
     ({!Low_level.Scope_order.entries}) or the oracle. *)
  let check_scope_order ~serial_loop_kernel ~stmt ~roots (plan : (_, _) Low_level.Scope_order.plan)
      =
    if not (List.is_empty plan.unconditional && List.is_empty plan.conditional) then (
      let oracle = scope_order_oracle ~serial_loop_kernel in
      let derived = Low_level.Scope_order.derived_plan oracle roots in
      let same_ir x y =
        Low_level.Scope_order.equal_key ~comp_prec x.Low_level.Scope_order.key
          y.Low_level.Scope_order.key
      in
      if not (Low_level.Scope_order.same_plan ~same_a:same_test ~same_b:same_ir plan derived) then
        invalid_arg
          "C_syntax.pp_local_defs: the scope emission order Low_level.Scope_order derives from the \
           IR differs from the one rendered (gh-ocannl-2213)";
      Option.iter stmt ~f:(fun stmt ->
          let precs = oracle.root_precs stmt in
          if not (List.equal Ops.equal_prec precs (List.map roots ~f:fst)) then
            invalid_arg
              "C_syntax.pp_local_defs: scope_order_oracle's root precisions differ from the ones \
               rendered (gh-ocannl-2213)"))

  (* The definitions run by ascending [scope_id], except that a definition follows the sibling
     definitions its body reads (gh-ocannl-1895). The scalar CSE replaces a copy nested in a body
     with a read of the statement's own scope, whose id can be the higher one: a gradient chain's
     [v25_d.grad] reads [v27_rw_x]. Scope purity leaves that dependency as the only thing the order
     can change, and ascending ids are kept wherever they already respect it, so such a kernel is
     the only one whose text moves. A cycle needs hand-built IR, and renders as it reads: a C
     compiler's undeclared identifier. *)
  (* gh-ocannl-2145: a definition from a short-circuiting [Where]'s arm runs under that arm's
     condition. Each runs under the disjunction of the conditions of its occurrences, of the reads of
     its local at operand position and (to a fixpoint) of the definitions reading it
     ({!Low_level.Scope_order.plan}) -- what each of them implies, so no read meets a local its body did not
     set, and a scope both arms need runs unconditionally, as either arm would run it. The
     unconditional definitions render as they always did; then the conditional ones'
     zero-initialized declarations; then the conditional bodies in one dependency order, each run of
     them under the same conditions in an [if] over those conditions. A condition reads no scope
     local ({!guard_arms}), so the bodies' reads are the only order to keep. The order is
     {!Low_level.Scope_order.plan}'s (gh-ocannl-2213), which [Access_fold]'s [Emitted] mode walks
     too; this renders it. *)
  let pp_local_defs ctx ?check (local_defs : local_def list) =
    let open PPrint in
    let plan =
      Low_level.Scope_order.plan ~same:same_test ~reads:(fun d -> Lazy.force d.reads) local_defs
    in
    Option.iter check ~f:(fun (stmt, roots) ->
        (check_scope_order ~serial_loop_kernel:ctx.serial_loop_kernel ~stmt ~roots) plan);
    let charge_reads reads =
      if !(ctx.render_census_enabled) && not (List.is_empty reads) then
        match !(ctx.render_stmt_reads) with Some acc -> acc := reads @ !acc | None -> ()
    in
    let publish_def (def : scope_def) =
      if !(ctx.render_census_enabled) then begin
        ctx.render_loop_census := def.render_loops @ !(ctx.render_loop_census);
        ctx.render_store_census := def.render_stores @ !(ctx.render_store_census);
        charge_reads def.render_reads
      end
    in
    let root =
      List.map plan.unconditional ~f:(fun (_, def) ->
          publish_def def;
          def.decl ^^ hardline ^^ def.body)
    in
    let literal ~alone (l : guard_lit) =
      charge_reads l.payload.reads;
      if not l.holds then string "!" ^^ parens l.payload.doc
      else if alone then l.payload.doc
      else parens l.payload.doc
    in
    let test paths =
      match paths with
      | [ [ l ] ] -> literal ~alone:true l
      | _ ->
          separate (string " || ")
            (List.map paths ~f:(fun path ->
                 parens (separate (string " && ") (List.map path ~f:(literal ~alone:false)))))
    in
    let conditional_docs =
      if List.is_empty plan.conditional then []
      else
        List.map plan.conditional ~f:(fun (_, def) -> def.zeroed_decl)
        @ List.map plan.groups ~f:(fun (paths, defs) ->
            string "if (" ^^ test paths ^^ string ") "
            ^^ brace_block
                 (separate hardline
                    (List.map defs ~f:(fun (_, def) ->
                         publish_def def;
                         def.body))))
    in
    separate hardline (root @ conditional_docs)

  let pp_scope_id id = PPrint.string (scope_local_ident id)

  (* The vector-extension typedef shared by the explicit-SIMD renderings: [lanes] elements of the
     compute precision (f32, f64, or -- where the target has native 16-bit arithmetic, gh-ocannl-516
     -- fp16, whose element type [HALF_T] is [_Float16] exactly when that probe passed). *)
  let vec_ext_typ ~prec ~lanes =
    let vtyp =
      Printf.sprintf "ocannl_vec%d%s" lanes
        (match prec with Ops.Double_prec _ -> "d" | Ops.Half_prec _ -> "h" | _ -> "f")
    in
    ( vtyp,
      PPrint.string
        (Printf.sprintf "typedef %s %s __attribute__((vector_size(%d)));" (B.typ_of_prec prec) vtyp
           (lanes * Ops.prec_in_bytes prec)) )

  (* The widest vector this loop can fill, [None] where even the narrowest cannot: see
     {!Backend_intf.simd_lanes_for} for why the width degrades per loop instead of being one number
     per machine, and for what the floor protects. *)
  let vec_lanes_for ~prec ~extent =
    simd_lanes_for ~vector_bytes:B.vector_file.bytes ~elt_bytes:(Ops.prec_in_bytes prec) ~extent

  (* The [`Packed_struct] rendering's own gate (gh-ocannl-1295). It does no vector arithmetic: it
     moves whole [vector_bytes] packs and computes every lane as a scalar, so the SIMD-arithmetic
     predicate [vector_prec_ok] is not its question. Its question is whether a pack type of the full
     width exists ([vec_typ_of_prec], the owner of that fact, asked through {!dialect_probe}: its
     refusal declines, its bug propagates; every one the gate admits is declared 16-byte aligned in
     the backend's builtins) and whether the packs are the nodes' own cells: a float precision that
     is the storage precision of every store target, as [lane_expr] requires of every load. A
     storage/compute seam (Metal's fp8, stored as a byte and computed in f32) declines here rather
     than reinterpreting a byte buffer as a [float4_t]. *)
  let packed_prec_ok ~store_precs prec =
    (match prec with
      | Ops.Half_prec _ | Ops.Bfloat16_prec _ | Ops.Single_prec _ | Ops.Double_prec _ -> true
      | _ -> false)
    && packed_lanes prec >= 2
    && List.for_all store_precs ~f:(Ops.equal_prec prec)
    && Option.is_some (dialect_probe (fun () -> B.vec_typ_of_prec ~length:(packed_lanes prec) prec))

  (* [mem] is an element access document ([x[offset]]); [&x[offset]] is the base of the narrow run
     it starts. The conversions themselves are backend builtins ([OCANNL_VEC_WIDEN_BFLOAT16] and
     friends in {!Builtins_cc}) rather than inline preprocessor arms, so a kernel body stays one
     line per load. A widening at an x86 register's width calls that width's macro
     ({!vec_widen_macro}, gh-ocannl-1072): gcc lowers the portable [__builtin_convertvector]
     spelling through general-purpose registers and the stack inside the register tile's k-loop. An
     fp16 narrowing does the same ({!vec_narrow_macro}, gh-ocannl-1101): gcc converts the portable
     spelling one lane at a time. *)
  let vec_bridge ~store_prec ~prec ~lanes ~vtyp ~need_typedef =
    let open PPrint in
    let base mem = string "&" ^^ mem in
    let call fn args = string (fn ^ "(") ^^ separate (string ", ") args ^^ string ");" in
    let widen_macro () = Option.value_exn (vec_widen_macro ~store_prec ~prec ~lanes) in
    let narrow_macro () = Option.value_exn (vec_narrow_macro ~store_prec ~prec ~lanes) in
    (* [~width] is the number of VALID lanes, [lanes] for a whole vector. A PARTIAL vector -- the
       register tiling's last column group, gh-ocannl-620 -- is zeroed, so its lanes past [width]
       hold 0 rather than whatever the register held, and only [width] elements cross the memory
       boundary in either direction: nothing past the extent is read or written. At full width every
       spelling below is the pre-gh-620 one, byte for byte. *)
    let declare ~width dst =
      string (if width < lanes then vtyp ^ " " ^ dst ^ " = {0};" else vtyp ^ " " ^ dst ^ ";")
    in
    let per_lane_load ~width ~dst ~mem =
      let pre, post = B.convert_precision ~from:store_prec ~to_:prec in
      string
        (Printf.sprintf "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) %s[ocannl_l__] = "
           width dst)
      ^^ string pre
      ^^ parens (base mem)
      ^^ string "[ocannl_l__]" ^^ string post ^^ semi
    in
    let per_lane_store ~width ~src ~mem =
      let pre, post = B.convert_precision ~from:prec ~to_:store_prec in
      string (Printf.sprintf "for (int ocannl_l__ = 0; ocannl_l__ < %d; ++ocannl_l__) " width)
      ^^ parens (base mem)
      ^^ string "[ocannl_l__] = " ^^ string pre
      ^^ string (Printf.sprintf "%s[ocannl_l__]" src)
      ^^ string post ^^ semi
    in
    let lane ~mem l = parens (base mem) ^^ string (Printf.sprintf "[%d]" l) in
    if Ops.equal_prec store_prec prec then
      (* A partial vector crosses lane by lane: an initializer naming its [width] elements (the
         lanes it omits are zero, as C specifies for an aggregate initializer) and one element store
         per lane. The whole-vector [__builtin_memcpy] at a byte count short of the vector
         (gh-ocannl-1071) made gcc materialize the zeroed register in a stack slot and copy the row
         into it, on every k step of the register tile's column tail; and a vector whose address
         [memcpy] takes lives in memory for the whole k-loop, so the width-counted store of a
         partial accumulator kept its register on the stack too. gcc builds the lane initializer
         with loads and inserts, and the per-lane stores with extracts, in registers; clang lowers
         either form in registers. *)
      ( (fun ~width ~dst ~mem ->
          if width < lanes then
            string (vtyp ^ " " ^ dst ^ " = {")
            ^^ nest 2 (flow (comma ^^ break 1) (List.init width ~f:(fun l -> lane ~mem l)))
            ^^ string "};"
          else
            declare ~width dst ^^ hardline
            ^^ string ("__builtin_memcpy(&" ^ dst ^ ", &")
            ^^ mem
            ^^ string (", sizeof(" ^ dst ^ "));")),
        fun ~width ~src ~mem ->
          if width < lanes then
            separate hardline
              (List.init width ~f:(fun l ->
                   lane ~mem l ^^ string (Printf.sprintf " = %s[%d];" src l)))
          else
            string "__builtin_memcpy(&" ^^ mem
            ^^ string (Printf.sprintf ", &%s, sizeof(%s));" src src) )
    else
      (* A PARTIAL vector of 16-bit storage crosses lane by lane too, for the identity arm's reason
         (gh-ocannl-1102): the bridges' width-counted [__builtin_memcpy] between the storage run and
         a zeroed vector made gcc build the vector in a stack slot on every k step of the register
         tile's column tail, and round-trip the narrowed accumulator through one at its store. So
         the storage bits are staged in a whole [lanes]-lane vector, built by a lane initializer
         (its lanes past [width] are zero) and stored by per-lane extracts, and the bridge converts
         that whole vector: a copy between two whole vectors is a register move. The staging lanes
         are 16-bit integers whatever the storage type is, reached through a [may_alias] pointer:
         where [HALF_T] is [_Float16], gcc moved each extracted [_Float16] lane through a stack slot
         of its own at [-march=sapphirerapids]. The bridge itself is handed a vector of the storage
         type ([conv], where that is not the staging type), bit-cast from or to the staging one as a
         whole, so a fallback arm that reads or writes it element by element accesses [HALF_T]s as
         [HALF_T]s. Each staging vector lives in a block of its own, so any number of them share one
         name. *)
      let elt = B.typ_of_prec store_prec in
      let pv, pc = partial_staging_idents in
      let staging ?conv () =
        Option.iter conv ~f:(fun c ->
            need_typedef c (vec_typedef_doc ~ctyp:elt ~name:c ~bytes:(lanes * 2)));
        let u16 = Printf.sprintf "ocannl_vec%du16" lanes in
        need_typedef u16 (vec_typedef_doc ~ctyp:"unsigned short" ~name:u16 ~bytes:(lanes * 2));
        need_typedef "ocannl_u16_alias"
          (string "typedef unsigned short ocannl_u16_alias __attribute__((may_alias));");
        u16
      in
      let bits_lane ~qual ~mem l =
        parens (string (Printf.sprintf "(%socannl_u16_alias *)" qual) ^^ base mem)
        ^^ string (Printf.sprintf "[%d]" l)
      in
      let block stmts = brace_block (separate hardline stmts) in
      let bridge ?conv ~widen ~narrow () =
        let bridged ~qual =
          string (Printf.sprintf "(%s%s *)&%s" qual elt (if Option.is_some conv then pc else pv))
        in
        ( (fun ~width ~dst ~mem ->
            if width < lanes then
              let u16 = staging ?conv () in
              declare ~width:lanes dst ^^ hardline
              ^^ block
                   ((string (Printf.sprintf "%s %s = {" u16 pv)
                    ^^ nest 2
                         (flow
                            (comma ^^ break 1)
                            (List.init width ~f:(bits_lane ~qual:"const " ~mem)))
                    ^^ string "};")
                    :: Option.to_list
                         (Option.map conv ~f:(fun c ->
                              string (Printf.sprintf "%s %s = (%s)%s;" c pc c pv)))
                   @ [ widen ~dst (bridged ~qual:"const ") ])
            else declare ~width dst ^^ hardline ^^ widen ~dst (base mem)),
          fun ~width ~src ~mem ->
            if width < lanes then
              let u16 = staging ?conv () in
              let lanes_out =
                List.init width ~f:(fun l ->
                    bits_lane ~qual:"" ~mem l ^^ string (Printf.sprintf " = %s[%d];" pv l))
              in
              block
                (match conv with
                | None ->
                    string (Printf.sprintf "%s %s;" u16 pv)
                    :: narrow ~src (bridged ~qual:"")
                    :: lanes_out
                | Some c ->
                    string (Printf.sprintf "%s %s;" c pc)
                    :: narrow ~src (bridged ~qual:"")
                    :: string (Printf.sprintf "%s %s = (%s)%s;" u16 pv u16 pc)
                    :: lanes_out)
            else narrow ~src (base mem) )
      in
      match store_prec with
      | Ops.Bfloat16_prec _ ->
          let u16, u32 = bf16_bit_typedefs ~lanes ~need_typedef in
          let args = [ string u16; string u32; OCaml.int lanes ] in
          bridge
            ~widen:(fun ~dst src -> call (widen_macro ()) (args @ [ string dst; src ]))
            ~narrow:(fun ~src dst -> call (narrow_macro ()) (args @ [ dst; string src ]))
            ()
      | Ops.Half_prec _ ->
          let h = Printf.sprintf "ocannl_vec%dh" lanes in
          (* [_Float16] exists only where the C preprocessor says so, and this typedef is the one
             place that needs the type name itself rather than a macro argument. *)
          need_typedef h
            (string "#if HAS_NATIVE_FLOAT16" ^^ hardline
            ^^ vec_typedef_doc ~ctyp:"_Float16" ~name:h ~bytes:(lanes * 2)
            ^^ hardline ^^ string "#endif");
          (* The storage-typed vector a partial column's bits are bit-cast to and from. *)
          bridge
            ~conv:(Printf.sprintf "ocannl_vec%dhs" lanes)
            ~widen:(fun ~dst src ->
              call (widen_macro ()) [ string vtyp; string h; OCaml.int lanes; string dst; src ])
            ~narrow:(fun ~src dst ->
              call (narrow_macro ()) [ string h; OCaml.int lanes; dst; string src ])
            ()
      | _ ->
          (* fp8 and any other narrow format: the arithmetic still vectorizes, only the conversion
             is per lane -- through the scalar path's own conversion, so parity is by
             construction. *)
          ( (fun ~width ~dst ~mem ->
              declare ~width dst ^^ hardline ^^ per_lane_load ~width ~dst ~mem),
            fun ~width ~src ~mem -> per_lane_store ~width ~src ~mem )

  (* Horizontal reduction of one vector register into the fresh scalar [out] (a statement list): a
     linear lane chain through the scalar combine — per-element semantics identical to the serial
     loop's. *)
  let vec_acc_lane_fold ~prec ~lanes ~op ~vname ~out : PPrint.document list =
    let open PPrint in
    string (Printf.sprintf "%s %s = %s[0];" (B.typ_of_prec prec) out vname)
    :: List.init (lanes - 1) ~f:(fun l ->
        string (out ^ " = ")
        ^^ B.binop_syntax prec op (string out) (string (Printf.sprintf "%s[%d]" vname (l + 1)))
        ^^ semi)

  (* The register a hardware-annotated loop binds, if this backend has one for its slot. Grid slots
     [>= 2] fold onto the hardware [.z] register (gh-ocannl-643, the [Low_level] hardware-axis
     section comment), so the backend is only ever asked for slots it names ([0..2]). The one place
     the "does this loop bind" question is answered: the loop rendering, the serialized reduce-lane
     classification and the binding-legality check all read it. *)
  let bound_register (a : Low_level.hardware_axis_info) : string option =
    let hw_slot = match a.ha_kind with `Grid when a.ha_slot >= 2 -> 2 | _ -> a.ha_slot in
    B.hardware_index ~kind:a.ha_kind ~slot:hw_slot

  (* A collective's block, opened by the comment line [header]: the loop index [i] bound to the lane
     register [reg], the contribution's [local_defs], [vname] holding this lane's contribution, the
     butterfly over one warp, then [tail]. *)
  let warp_shuffle_block ~header ~i ~reg ~ctyp ~vname ~combine ~local_defs ~contrib_doc tail =
    let open PPrint in
    let cast = "(" ^ String.strip B.loop_index_type ^ ")" in
    string header
    ^^ nest 2
         (hardline
         ^^ string ("const " ^ B.loop_index_type)
         ^^ pp_symbol i
         ^^ string (" = " ^ cast ^ reg ^ ";")
         ^^ hardline
         ^^ (if PPrint.is_empty local_defs then empty else local_defs ^^ hardline)
         ^^ string (ctyp ^ " " ^ vname ^ " = ")
         ^^ contrib_doc ^^ semi ^^ hardline
         ^^ shuffle_stages ~combine ~vname ~width:B.warp_size
         ^^ hardline ^^ tail)
    ^^ hardline ^^ rbrace

  let workgroup_barrier () = PPrint.string (Option.value_exn ~here:[%here] B.barrier_syntax)

  (* The vectorized renderings' common gate: a vector file of at least 8 bytes, a loop from 0, and
     no routine logging (logged runs stay serial and deterministic). *)
  let simd_declined ~from_ =
    B.vector_file.bytes < 8 || from_ <> 0 || Utils.debug_log_from_routines ()

  (* The counter a vectorized rendering's main loop and its serial tail both advance, declared ahead
     of them. *)
  let simd_counter_decl ivar = PPrint.string (Printf.sprintf "%s%s = 0;" B.loop_index_type ivar)

  (* Past one warp: the workgroup-shared slots [pname] of the [num_warps] per-warp totals, lane 0 of
     each warp storing its [vname] there, then the barrier before any lane reads them. *)
  let stage_warp_partials ~ident ~ctyp ~vname ~pname ~num_warps =
    let open PPrint in
    let warp = B.warp_size in
    string
      (Printf.sprintf "%s%s %s[%d];"
         (Option.value_exn ~here:[%here] B.shared_decl_prefix)
         ctyp pname num_warps)
    ^^ hardline
    ^^ string
         (Printf.sprintf "if ((%s & %d) == 0) { %s[%s >> %d] = %s; }" ident (warp - 1) pname ident
            (Int.ceil_log2 warp) vname)
    ^^ hardline ^^ workgroup_barrier () ^^ hardline

  let private_array_cell_of ctx tn =
    Option.filter
      (B.private_array_cell (Lazy.force tn.Tn.storage_prec))
      ~f:(fun _ -> (not (Set.mem ctx.current_workgroup_shared tn)) && is_local ctx tn)

  let load_cell ctx tn doc =
    let open PPrint in
    match private_array_cell_of ctx tn with
    | None -> doc
    | Some cell -> string cell.load_cell ^^ parens doc

  let store_cell ctx tn doc =
    let open PPrint in
    match private_array_cell_of ctx tn with
    | None -> doc
    | Some cell -> string cell.store_cell ^^ parens doc

  (* Resolve a logged store's source line: keep an explicit non-blank [debug] text verbatim, and
     render unannotated stores through the batch-wide pure [%cd] printer (gh-ocannl-2855). *)
  let resolve_store_source ctx ~debug stmt =
    if String.for_all debug ~f:Char.is_whitespace then Lazy.force ctx.store_source stmt else debug

  (* The logged form of the cell store [tn[offset] = value] of the [Set] and [Set_dynamic] arms.
     [value_doc] is already narrowed to the storage precision, so the temporary carrying it into the
     log statement takes the storage type; the trace prints the cell's old value beside it. [source]
     is the statement's own text (falling back to [stmt]'s [%cd] rendering when empty), and
     [value_trace] {!debug_float}'s rendering of the value. *)
  let logged_cell_store ctx tn ~ident_doc ~offset_doc ~store_prec ~value_doc ~stmt ~source
      ~value_trace:(debug_val_doc, pp_args_docs) =
    let open PPrint in
    let new_var = string log_set_temporary in
    let decl =
      string (B.typ_of_prec store_prec) ^^ space ^^ new_var ^^ string " = " ^^ value_doc ^^ semi
    in
    let offset_spec, offset_arg_doc = B.log_index_arg offset_doc in
    let log_args_for_printf =
      offset_arg_doc
      :: log_value_args store_prec (load_cell ctx tn (ident_doc ^^ brackets offset_doc))
      @ log_value_args store_prec new_var @ pp_args_docs
    in
    let value_base_msg =
      Printf.sprintf "%s[%s]{=%s} = %s = %s\n" (get_code_ident tn) offset_spec
        (log_value_spec store_prec) (log_value_spec store_prec)
        (log_format_of_debug debug_val_doc)
    in
    let source = resolve_store_source ctx ~debug:source stmt in
    let log_doc =
      store_trace
        ~comment:("# " ^ log_literal source ^ "\n")
        [ log_statement ~base_message_literal:value_base_msg log_args_for_printf ]
    in
    let store =
      ident_doc ^^ brackets offset_doc ^^ string " = " ^^ store_cell ctx tn new_var ^^ semi
    in
    decl ^^ hardline ^^ log_doc ^^ hardline ^^ store

  (* Whether the body of an outermost [Grid] loop over [sym] tolerates its iterations being
     partitioned into chunks that execute on parallel CPU threads. Materialized accesses are the
     annotating pass's obligation: the default CPU preset proves the loop's own iterations
     independent ({!Schedule.default_cpu}'s per-nest hazard analysis over exactly this symbol), and
     the renderer's store-separation check ([refuse_unseparated_thread_write]) refuses a store this
     loop does not separate. Across statements nothing needs proving: nests execute as separate
     parallel loops with a join in between, and code outside [Grid] loops runs once on the calling
     thread — the fork-join model [validate_parallel ~fork_join] encodes (gh-ocannl-1458). The
     hazards are the stack arrays of [Local]-placement nodes: on GPU each thread gets a private
     copy, so a GPU-valid kernel may legally write them grid-invariantly (identical values per
     iteration) -- under one shared function-scope array that is a data race. A local written under
     the loop must satisfy one of:

     - Shared rule: every access to it (read or write) mentions [sym], and all accesses agree on
     every index component that mentions [sym] -- the same agreement rule as the default annotator's
     hazard analysis (mere mention is not enough, e.g. a stencil write [tmp[i]] + read [tmp[i-1]]
     both mention [sym] but reach across iterations). Distinct iterations then touch disjoint cells
     of one function-scope array. - Privatization rule: ALL of the node's accesses in the kernel sit
     inside the outermost [Grid] loops binding [sym] (gh-ocannl-2324: [Schedule.Partition] and
     [full_block_split] copy a [Grid] loop body without renaming its symbol), and in each such loop
     body accessing the node, its first access per iteration is a standalone covering write -- a
     whole-array rewrite that completes before any other access to it executes (the write-dominance
     check of [first_access_standalone_covering]) -- so no value flows between iterations or across
     sibling loops and each chunk can own a block-scope copy. This is what in-kernel packing [Stage]
     tiles and statement-site masked fragments satisfy (gh-ocannl-469, gh-ocannl-2324). Locals in
     [force_privatize] were privatized by a sibling loop binding [sym] and therefore have no
     function-scope declaration: they must pass the privatization rule here too instead of taking
     the shared rule. The combined per-chunk footprint of every privatized local in this loop is
     capped by [per_chunk_private_bytes_cap], checked once the whole footprint is known, so a
     decline states it (gh-ocannl-1668).

     Under [`Dispatch] (the blocks extension), a block cannot refer to a declaration with an array
     type at all -- even read-only -- but it captures pointers by value, so every non-privatized
     local accessed under the loop is recorded for a pointer-alias declaration
     ([current_local_ptr_alias]). [Set_local] scope locals must have their declaration within the
     loop body (block scope = per-chunk storage). Opaque statements and barriers disqualify.

     Returns [Ok (privatized, ptr_aliased, shared, private_bytes)] when the loop can render in
     parallel, and otherwise the first rule that failed. *)
  let parallel_grid_safe ctx ~sym ~grid_range ~(global_counts : int Hashtbl.M(Int).t)
      ~(group_counts : int Hashtbl.M(Int).t) ~(force_privatize : Set.M(Tn).t) (body : Low_level.t) :
      (Tn.t list * Tn.t list * Set.M(Tn).t * int, grid_serial_reason) Result.t =
    let mentions_comp = Indexing.axis_index_mentions_symbol sym in
    let loop_ident = Indexing.symbol_ident sym in
    let locals : grid_local_info Hashtbl.M(Int).t = Hashtbl.create (module Int) in
    (* The locals in the order the body first accesses them, latest first. They are judged in that
       order, and the privatized ones returned in it: the chunk's declarations, which of two
       equal-sized tiles keeps the stack ({!heap_locals}) and the first refusal are then the
       program's, where the table's order follows the nodes' uids, hence how many nodes the session
       minted before (gh-ocannl-1877). *)
    let locals_rev = ref [] in
    (* Keyed by the full scope id -- node and integer, the identity the rendered C name carries. *)
    let declared_scopes = Hash_set.create (module Low_level.Scope_id) in
    let ok = ref true in
    let opaque = ref false in
    let access ~write ~kind tn idcs =
      if (is_local ctx) tn then (
        let info =
          Hashtbl.find_or_add locals tn.Tn.uid ~default:(fun () ->
              let info = { gl_tn = tn; gl_written = false; gl_accs = []; gl_count = 0 } in
              locals_rev := info :: !locals_rev;
              info)
        in
        info.gl_count <- info.gl_count + 1;
        info.gl_written <- info.gl_written || write;
        info.gl_accs <- (write, kind, idcs) :: info.gl_accs)
    in
    iter_local_accesses body ~access ~on_stmt:(function
      | `Opaque ->
          ok := false;
          opaque := true
      | `Declare_local id -> Hash_set.add declared_scopes id
      | `Set_local id -> if not (Hash_set.mem declared_scopes id) then ok := false);
    if not !ok then Error (if !opaque then Grid_opaque_body else Grid_scope_local_escapes)
    else
      let privatized = ref [] and ptr_aliased = ref [] and shared = ref (Set.empty (module Tn)) in
      let failed = ref None in
      let private_bytes = ref 0 in
      (* The box environment for the affine conflict query: the Grid loop itself plus every loop
         bound under its body. Loops enclosing the Grid loop are shared across chunks (chunks of one
         dispatch execute under the same outer-iteration values, with a join before the next), which
         is exactly the query's treatment of unlisted symbols. *)
      let env = Affine.Loop_ranges.bind (Low_level.loop_ranges body) sym grid_range in
      let range = Affine.Loop_ranges.find env in
      let dup = Affine.Loop_ranges.mem env in
      (* Stops at the first local no rule admits, which records why in [failed]. *)
      let (_all_admitted : bool) =
        List.for_all (List.rev !locals_rev) ~f:(fun info ->
            (* The legacy procedural shared rule (every access mentions [sym] and all accesses agree
               on every mentioning component), kept for [legality_crosscheck]. *)
            let procedural_shared_ok () =
              (not info.gl_written)
              ||
              let maps = List.map info.gl_accs ~f:(fun (_, _, m) -> m) in
              List.for_all maps ~f:(fun idcs -> Array.exists idcs ~f:mentions_comp)
              &&
              let rank = List.fold maps ~init:0 ~f:(fun m a -> max m (Array.length a)) in
              let agree = ref true in
              for p = 0 to rank - 1 do
                let comps =
                  List.map maps ~f:(fun a ->
                      if p < Array.length a then a.(p) else Indexing.Fixed_idx 0)
                in
                if List.exists comps ~f:mentions_comp then
                  match comps with
                  | [] -> ()
                  | c0 :: rest ->
                      if not (List.for_all rest ~f:(Indexing.equal_axis_index c0)) then
                        agree := false
              done;
              !agree
            in
            (* Shared rule by affine query: chunks share one function-scope array, so every access
               pair involving a write must have its conflicts confined to a single chunk of [sym]
               ([Same_thread]) or be disjoint outright — which also admits patterns the agreement
               rule could only decline (constant-offset or strided-disjoint cells). *)
            let shared_ok =
              (not (Set.mem force_privatize info.gl_tn))
              && ((not info.gl_written)
                 ||
                 (* The coordinate view (gh-ocannl-1162): a vector store's run is stated to the
                    view, never written into the map as a placeholder. *)
                 let dims = Lazy.force info.gl_tn.Tn.dims in
                 let interp (kind, idcs) =
                   match kind with
                   | `Whole -> None
                   | `Exact -> Some (Affine.view ~dims idcs)
                   | `Vec length ->
                       if Array.is_empty idcs then None
                       else Some (Affine.view ~range ~vec:(Affine.Run length) ~dims idcs)
                 in
                 let witness = ref "" in
                 let q =
                   List.for_all info.gl_accs ~f:(fun (wx, kx, mx) ->
                       List.for_all info.gl_accs ~f:(fun (wy, ky, my) ->
                           (not (wx || wy))
                           ||
                           match (interp (kx, mx), interp (ky, my)) with
                           | Some l, Some r -> (
                               match
                                 Affine.pair_conflict ~left_range:range ~right_range:range
                                   ~dup_left:dup ~dup_right:dup
                                   ~pairs:[ (sym, sym) ]
                                   ~left:l ~right:r
                               with
                               | Affine.Disjoint | Affine.Same_thread -> true
                               | Affine.Cross_thread wit ->
                                   witness := wit;
                                   false)
                           | _ ->
                               witness := "statically unknown cells (whole-node or dynamic access)";
                               false))
                 in
                 Affine.crosscheck ~site:"cc pool-parallel shared rule"
                   ~context:(fun () ->
                     Stdlib.Format.asprintf "%a under Grid loop %s" Tn.Debug_name.pp
                       (Tn.debug_name info.gl_tn) loop_ident)
                   ~procedural_safe:procedural_shared_ok ~query_safe:q ~witness:!witness;
                 q)
            in
            if shared_ok then (
              shared := Set.add !shared info.gl_tn;
              (match B.parallel_grid_syntax with
              | `Dispatch -> ptr_aliased := info.gl_tn :: !ptr_aliased
              | `Openmp | `None -> ());
              true)
            else
              let all_inside =
                match
                  ( Hashtbl.find global_counts info.gl_tn.Tn.uid,
                    Hashtbl.find group_counts info.gl_tn.Tn.uid )
                with
                | Some total, Some in_group -> total = in_group
                | _ -> false
              in
              if not all_inside then (
                failed :=
                  Some
                    (Grid_local_accessed_outside
                       (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name info.gl_tn)));
                false)
              else if not (first_access_standalone_covering info.gl_tn body) then (
                failed :=
                  Some
                    (Grid_local_not_covering
                       (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name info.gl_tn)));
                false)
              else (
                private_bytes :=
                  !private_bytes
                  + Tn.num_elems info.gl_tn
                    * Ops.prec_in_bytes (Lazy.force info.gl_tn.Tn.storage_prec);
                privatized := info.gl_tn :: !privatized;
                true))
      in
      let cap = Lazy.force per_chunk_private_bytes_cap in
      match !failed with
      | Some why -> Error why
      | None when !private_bytes > cap ->
          Error (Grid_private_over_cap { private_bytes = !private_bytes; cap })
      | None -> Ok (List.rev !privatized, !ptr_aliased, !shared, !private_bytes)

  (* The outermost [Grid] loops safe to render in parallel, with each symbol's privatized locals and
     (under [`Dispatch]) the pointer-aliased function-scope locals. Nested [Grid] loops render
     serially inside a chunk (still correct: write coverage holds per grid index). Runtime kernel
     logging writes to a shared FILE, so parallel rendering is skipped under
     [debug_log_from_routines]. Every outermost [Grid] loop of two or more iterations the pool gate
     reaches is recorded in the Grid census, with the rule that kept it serial if one did
     (gh-ocannl-1668).

     All outermost [Grid] loops binding one index symbol are judged as one unit (gh-ocannl-2324):
     [Schedule.Partition] and [full_block_split] duplicate a [Grid] loop body without renaming its
     symbol, and a privatized local is omitted from function-scope declarations, so either every
     occurrence binding the symbol renders on the pool (each declaring its own chunk-private copy)
     or none does. Soundness and per-chunk footprint checks hold per occurrence; the launch floor
     holds for the group when at least one multi-trip occurrence reaches [cc_grid_min_updates], so a
     smaller sibling (e.g. a non-epilogue [k_full] segment or an asymmetric [full_block_split] copy)
     cannot serialize a sibling that clears the floor. *)
  let collect_parallel_grid ctx (llc : Low_level.t) :
      Set.M(Indexing.Symbol).t * Tn.t list Map.M(Indexing.Symbol).t * Set.M(Tn).t =
    let empty =
      (Set.empty (module Indexing.Symbol), Map.empty (module Indexing.Symbol), Set.empty (module Tn))
    in
    if
      Poly.equal B.parallel_grid_syntax `None
      || B.parallel_grid_chunks <= 1 || Utils.debug_log_from_routines ()
    then empty
    else (
      ctx.grid_pool_available := true;
      let record ~repeated index site =
        (match site with
        | Grid_pool _ -> ()
        | Grid_serial why ->
            (declinef ctx) "Grid loop %s stays serial%s: %s" (Indexing.symbol_ident index)
              (if repeated then " (a repeated launch)" else "")
              (grid_serial_reason_string why));
        if ctx.grid_census_enabled then
          ctx.grid_census :=
            { kernel = ctx.current_kernel_name; loop = Indexing.symbol_ident index; site }
            :: !(ctx.grid_census)
      in
      (* Whole-kernel access counts per local, so [parallel_grid_safe] can tell when a local's
         accesses all sit inside the outermost [Grid] loops binding one symbol (the privatization
         rule). Same traversal, so the counts are comparable by construction. *)
      let global_counts : int Hashtbl.M(Int).t = Hashtbl.create (module Int) in
      iter_local_accesses llc
        ~access:(fun ~write:_ ~kind:_ tn _ ->
          if (is_local ctx) tn then Hashtbl.incr global_counts tn.Tn.uid)
        ~on_stmt:(fun _ -> ());
      let syms = ref (Set.empty (module Indexing.Symbol)) in
      let privs = ref (Map.empty (module Indexing.Symbol)) in
      let aliases = ref (Set.empty (module Tn)) in
      let floor = grid_min_updates () in
      let occs_rev = ref [] in
      let next_id = ref 0 in
      let rec collect_occs ~repeated (llc : Low_level.t) =
        match llc with
        | Low_level.For_loop { axis = Grid; index; from_; to_; body; _ } ->
            let id = !next_id in
            Int.incr next_id;
            occs_rev := (id, llc, index, from_, to_, body, repeated) :: !occs_rev
        | For_loop { from_; to_; body; _ } -> collect_occs ~repeated:(repeated || to_ > from_) body
        | If { body; _ } -> collect_occs ~repeated body
        | Seq (a, b) ->
            collect_occs ~repeated a;
            collect_occs ~repeated b
        | _ -> ()
      in
      collect_occs ~repeated:false llc;
      let occs = List.rev !occs_rev in
      let site_by_occ = Array.create ~len:!next_id None in
      let group_order_rev = ref [] in
      let groups = Hashtbl.create (module Indexing.Symbol) in
      List.iter occs ~f:(fun ((_, _, index, _, _, _, _) as occ) ->
          if not (Hashtbl.mem groups index) then group_order_rev := index :: !group_order_rev;
          Hashtbl.add_multi groups ~key:index ~data:occ);
      List.iter (List.rev !group_order_rev) ~f:(fun sym ->
          let group_occs = List.rev (Hashtbl.find_exn groups sym) in
          if List.exists group_occs ~f:(fun (_, _, _, from_, to_, _, _) -> to_ > from_) then (
            let group_counts : int Hashtbl.M(Int).t = Hashtbl.create (module Int) in
            List.iter group_occs ~f:(fun (_, _, _, _, _, body, _) ->
                iter_local_accesses body
                  ~access:(fun ~write:_ ~kind:_ tn _ ->
                    if (is_local ctx) tn then Hashtbl.incr group_counts tn.Tn.uid)
                  ~on_stmt:(fun _ -> ()));
            let eval_occ ~force_privatize (_, _, _, from_, to_, body, _) =
              if from_ <> 0 || to_ < from_ then Error (Grid_offset_range { from_; to_ })
              else
                (parallel_grid_safe ctx) ~sym ~grid_range:(from_, to_) ~global_counts ~group_counts
                  ~force_privatize body
            in
            let results =
              List.map group_occs ~f:(fun occ ->
                  (occ, eval_occ ~force_privatize:(Set.empty (module Tn)) occ))
            in
            (* Cross-occurrence consistency: any local privatized by one occurrence leaves
               function-scope declarations, so every sibling occurrence accessing it must also
               privatize it (standalone covering write, counted in its chunk footprint). *)
            let results =
              if List.for_all results ~f:(fun (_, r) -> Result.is_ok r) then
                let group_priv =
                  List.fold results
                    ~init:(Set.empty (module Tn))
                    ~f:(fun acc (_, r) ->
                      match r with
                      | Ok (priv, _, _, _) -> List.fold priv ~init:acc ~f:Set.add
                      | Error _ -> acc)
                in
                if Set.is_empty group_priv then results
                else
                  List.map results ~f:(fun (occ, r) ->
                      match r with
                      | Ok (_, _, shared, _) when not (Set.is_empty (Set.inter shared group_priv))
                        ->
                          (occ, eval_occ ~force_privatize:group_priv occ)
                      | _ -> (occ, r))
              else results
            in
            match
              List.find_map results ~f:(fun (_, r) ->
                  match r with Error why -> Some why | Ok _ -> None)
            with
            | None ->
                let max_updates =
                  if floor <= 0 then 0
                  else
                    List.fold group_occs ~init:0 ~f:(fun acc (_, stmt, _, from_, to_, _, _) ->
                        if to_ > from_ then Int.max acc (grid_update_count ~cap:floor stmt) else acc)
                in
                if floor > 0 && max_updates < floor then
                  List.iter results ~f:(fun ((id, stmt, _, from_, to_, _, _), _) ->
                      if to_ > from_ then
                        let updates = grid_update_count ~cap:floor stmt in
                        site_by_occ.(id) <-
                          Some (Grid_serial (Grid_below_min_updates { updates; floor })))
                else (
                  syms := Set.add !syms sym;
                  let seen_priv = Hash_set.create (module Int) in
                  let merged_priv_rev = ref [] in
                  List.iter results ~f:(fun ((id, _, _, from_, to_, _, _), r) ->
                      match r with
                      | Ok (priv, ptr_aliased, _, private_bytes) ->
                          List.iter priv ~f:(fun tn ->
                              if not (Hash_set.mem seen_priv tn.Tn.uid) then (
                                Hash_set.add seen_priv tn.Tn.uid;
                                merged_priv_rev := tn :: !merged_priv_rev));
                          aliases := List.fold ptr_aliased ~init:!aliases ~f:Set.add;
                          if to_ > from_ then site_by_occ.(id) <- Some (Grid_pool { private_bytes })
                      | Error _ -> assert false);
                  let merged_priv = List.rev !merged_priv_rev in
                  if not (List.is_empty merged_priv) then
                    privs := Map.set !privs ~key:sym ~data:merged_priv)
            | Some first_why ->
                List.iter results ~f:(fun ((id, _, _, from_, to_, _, _), r) ->
                    if to_ > from_ then
                      let why = match r with Error why -> why | Ok _ -> first_why in
                      site_by_occ.(id) <- Some (Grid_serial why))));
      List.iter occs ~f:(fun (id, _, index, _, _, _, repeated) ->
          Option.iter site_by_occ.(id) ~f:(record ~repeated index));
      (!syms, !privs, !aliases))

  (* gh-ocannl-1669: which of the [Local] arrays one scope declares go on the heap, given the bytes
     of stack [budget] the scope may use ([routine_stack_locals_bytes] for the function scope,
     [chunk_stack_locals_bytes] for a pool chunk). The smallest take the stack -- they are the ones
     an allocation per call would cost the most against -- in order of size, then of [tns], until
     the next would overflow the budget; that one and every larger array take the heap. Empty on a
     backend without [heap_local_arrays]. *)
  let heap_locals
      ?(bytes = fun tn -> Tn.num_elems tn * Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec))
      ~budget (tns : Tn.t list) : Set.M(Tn).t =
    if not B.heap_local_arrays then Set.empty (module Tn)
    else
      List.mapi tns ~f:(fun k tn -> (bytes tn, k, tn))
      |> List.sort ~compare:(fun (b1, k1, _) (b2, k2, _) -> [%compare: int * int] (b1, k1) (b2, k2))
      |> List.fold
           ~init:(0, Set.empty (module Tn))
           ~f:(fun (used, heap) (b, _, tn) ->
             if Set.is_empty heap && used + b <= budget then (used + b, heap)
             else (used, Set.add heap tn))
      |> snd

  (* Releases a {!local_array_decl ~heap} array at the end of its declaring scope. *)
  let heap_local_free (tn : Tn.t) : PPrint.document =
    PPrint.string (heap_local_free_line (get_ident tn))

  let local_array_type ctx tn =
    match private_array_cell_of ctx tn with
    | None -> B.typ_of_prec (Lazy.force tn.Tn.storage_prec)
    | Some cell -> cell.cell_type

  (* Renders a [Local]-placement (routine-scope scratch) array declaration; shared by
     [compile_proc]'s function-scope [local_decls] and the per-chunk declarations of pool-parallel
     [Grid] loops. With [alias_ptr], the array gets a mangled name and a [const] pointer alias under
     the node's ident: [`Dispatch] blocks cannot refer to array declarations but capture pointers by
     value, and array indexing syntax is unchanged through the pointer.

     With [heap] (gh-ocannl-1669, see {!heap_locals}), the node's ident is instead a [const] pointer
     into a heap allocation, aligned as the stack array would be: indexing is unchanged, a block
     captures the pointer by value (so no alias is needed), and {!heap_local_free} releases it at
     the end of the declaring scope. *)
  let local_array_decl ?(alias_ptr = false) ?(heap = false) ~typ ~zero_init (tn : Tn.t) :
      PPrint.document =
    let open PPrint in
    let ident = get_ident tn in
    if heap then heap_local_decl ~typ ~ident ~zero_init tn
    else
      let arr_name = if alias_ptr then derived_name mem_alias_derivation ident else ident in
      let align_doc =
        (* SIMD alignment for plain stack arrays (gh-ocannl-164). *)
        match B.aligned_local_attr with
        | Some attr -> string (" " ^ attr)
        | None -> empty
      in
      let init_doc = if zero_init then string " = {0}" else empty in
      let decl =
        string typ ^^ space ^^ string arr_name
        ^^ brackets (OCaml.int (Tn.num_elems tn))
        ^^ align_doc ^^ init_doc ^^ semi
      in
      if alias_ptr then
        decl ^^ hardline ^^ string (Printf.sprintf "%s * const %s = %s;" typ ident arr_name)
      else decl

  (* Recognize the exact scalar fallback region synthesized by
     [Schedule.contract_tensorized_accumulator]:

     lane { if lane==0 { fragment <- target } }; for k_o { ... Tile_mma(d=fragment) ... }; lane { if
     lane==0 { target <- fragment } }.

     The marker on [optimized] makes this structural, not a proof over arbitrary user IR. The
     structure is [Low_level.fragment_region]'s, which [Schedule.op_legality] also reads
     (gh-ocannl-1342: [Schedule.fragment_scope_violations] refuses the moves that leave a marked
     fragment's [Tile_mma] outside every scope recognized here, along the route [pp_ll] takes to
     this function). A backend hook may replace the region; declining leaves the ordinary
     local-array rendering untouched. *)
  let render_mma_fragment_scope ctx ~render (c : Low_level.t) : PPrint.document option =
    let open Low_level in
    let open PPrint in
    let operand_space tn : mma_space = ((thread_storage ctx) tn :> mma_space) in
    (* The a/b operands of a fragment scope are described, not addressed: no pointer is rendered for
       them here. Their addresses belong to the [Tile_mma] sites inside the reduction loop, which
       re-render them where a pipelined tile's buffer rotation is in scope (gh-ocannl-487) — at this
       scope-level position, outside the rotor loop, it is not renderable at all. *)
    let source ld (tn, idcs) =
      let dims = Lazy.force tn.Tn.dims in
      let prec = Lazy.force tn.Tn.storage_prec in
      (prec, (ld, operand_space tn, (operand_layout ctx) tn ~ld ~idcs ~dims))
    in
    (* The accumulator target, in contrast, is addressed at scope level: the fragment load and store
       bracketing the reduction read and write it. It is never a pipelined tile. *)
    let operand ld (tn, idcs) =
      let dims = Lazy.force tn.Tn.dims in
      let prec = Lazy.force tn.Tn.storage_prec in
      let ptr = parens (string (get_ident tn) ^^ string " + " ^^ pp_array_offset (idcs, dims)) in
      (prec, (ptr, ld, operand_space tn, (operand_layout ctx) tn ~ld ~idcs ~dims))
    in
    (* [fr_rest] is any statements following the marked region in the same body — in particular the
       lane-0 epilogue statement fused by [Schedule.Fuse_epilogue] (gh-ocannl-486). They render
       after the region's rendering: the backend hooks end with the visibility barrier that the
       epilogue's re-reads of the just-stored target need. The region itself is
       [Low_level.fragment_region]'s, shared with the cost model's operand-load count
       (gh-ocannl-1254). *)
    match Low_level.fragment_region c with
    | Some
        {
          fr_init = init;
          fr_reduction = reduction;
          fr_store = store;
          fr_rest = rest;
          fr_fragment = fragment;
          fr_target = target;
          fr_target_base = target_base;
          fr_target_ld = t_ld;
          fr_tile = Tile_mma { a; b; ta; tb; m; n; k; lda; ldb; _ };
        }
      when Set.mem ctx.current_simdgroup_fragments fragment -> (
        let d_prec, target_raw = operand t_ld (target, target_base) in
        let a_prec, a_raw = source lda a in
        let b_prec, b_raw = source ldb b in
        (* Operands whose layout no intrinsic load form matches (the element-granularity swizzle; a
           b128 tile not addressable from its origin) decline the fragment hooks; falling through to
           [None] keeps the ordinary rendering, whose [Tile_mma]s decline to the swizzle-aware
           scalar fallback. A [`Swizzled_b128] staged tile does NOT decline here (gh-ocannl-481 item
           3, D3): the per-call hooks below judge it, and an accumulator-resident wmma scope that
           cannot feed from [ldmatrix] declines there — leaving the ordinary [mma_syntax] path,
           which can. *)
        match (narrow_operand target_raw, narrow_source a_raw, narrow_source b_raw) with
        | Some target_op, Some a_src, Some b_src -> (
            let fragment_name =
              derived_name mma_fragment_derivation (Int.to_string fragment.Tn.uid)
            in
            let render_with active =
              let old = !(ctx.active_mma_accumulator) in
              ctx.active_mma_accumulator := Some active;
              Exn.protect
                ~f:(fun () -> render reduction)
                ~finally:(fun () -> ctx.active_mma_accumulator := old)
            in
            (* gh-ocannl-1308: a forced decline is taken HERE, at the scope, before either backend
               hook is asked -- the path a backend with no fragment hook and no intrinsic for the
               call takes (cc, an unsupported format): the region renders through the local array
               below, and each [Tile_mma] in it then declines per statement. Forcing only the
               statement would leave it rendering scalar code over the hook's intrinsic fragment,
               which has no local array to address. *)
            let forced = Utils.tile_mma_decline_forced () in
            let fragment_doc =
              if Utils.debug_log_from_routines () || forced then None
              else
                Option.bind B.mma_fragment_syntax ~f:(fun emit ->
                    emit ~d_prec ~a_prec ~b_prec ~m ~n ~k ~fragment:fragment_name ~target:target_op
                      ~a:a_src ~b:b_src ~body:(fun () ->
                        render_with (Active_fragment (fragment, fragment_name))))
            in
            let rendered =
              match fragment_doc with
              | Some _ as doc -> doc
              | None when Utils.debug_log_from_routines () || forced -> None
              | None ->
                  Option.bind B.mma_syntax ~f:(fun emit ->
                      (* When the fragment hook declined this call (HIP until its
                         persistent-fragment mapping lands, CUDA's fp8 combination, unsupported
                         precisions), preserve the existing per-[k_o] intrinsic path by aliasing the
                         marked local back to the original target when that exact MMA call is
                         supported. Unsupported calls retain the explicit lane-0 local-array
                         fallback.

                         This is [mma_syntax] as a support predicate: the emission it returns is
                         never applied here — the reduction is re-rendered below, and each
                         [Tile_mma] applies its own, in a position where the a/b addresses (a
                         pipelined tile's rotating copy among them, gh-ocannl-487) exist. *)
                      match
                        emit ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k ~d:target_op ~a:a_src ~b:b_src
                      with
                      | Some _ -> Some (render_with (Active_target (fragment, target, target_op)))
                      | None -> None)
            in
            if Option.is_some fragment_doc then (
              ctx.emitted_mma_triples := (d_prec, a_prec, b_prec) :: !(ctx.emitted_mma_triples);
              if ctx.mma_census_enabled then
                ctx.mma_scope_census := ctx.current_kernel_name :: !(ctx.mma_scope_census);
              if !(ctx.render_census_enabled) then
                record_store_render ctx target
                  ~reads:(reads_of_uids [ target.Tn.uid; (fst a).Tn.uid; (fst b).Tn.uid ])
                  Store_mma);
            match rendered with
            | Some doc ->
                ctx.rendered_simdgroup_fragments :=
                  Set.add !(ctx.rendered_simdgroup_fragments) fragment;
                Some (separate hardline (doc :: List.map rest ~f:render))
            | None ->
                (* Scalar/local fallback: lane 0 performs the synthesized transfers. Hardware
                   backends need the same outer visibility barriers as the ordinary Tile_mma
                   load/store path, so the init observes sibling zeroing and later statements
                   observe the final store. Serial C renderers need no barriers. *)
                let body_doc =
                  separate hardline (List.map (init :: reduction :: store :: rest) ~f:render)
                in
                Some
                  (match B.barrier_syntax with
                  | Some barrier ->
                      string barrier ^^ hardline ^^ body_doc ^^ hardline ^^ string barrier
                  | None -> body_doc))
        | _ -> None)
    | _ -> None

  let try_mma_fragment_scope ctx ~render c =
    if Set.is_empty ctx.current_simdgroup_fragments then None
    else (render_mma_fragment_scope ctx) ~render c

  type register_tile_decline =
    | Packed_struct_vector_style
    | Vector_bytes_too_small of int
    | Debug_log_from_routines
    | Transposed_b
    | Swizzled_operand
    | Pipelined_operand
    | Accum_prec_diverges of { acc : Ops.prec; comp : Ops.prec }
    | Prec_not_vector_capable of Ops.prec
    | Mixed_operand_compute_precs
    | Unfused_narrow_compute_prec
    | Not_fused_fma
    | Requested_geometry_rejected of { requested : Register_tile.t; why : string }
    | Register_file_too_small of int
    | Columns_below_vector_width of { n : int; lanes : int }

  let register_tile_decline_reason = function
    | Packed_struct_vector_style -> "packed-struct vector style"
    | Vector_bytes_too_small bytes -> Printf.sprintf "vector_bytes = %d < 8" bytes
    | Debug_log_from_routines ->
        "debug_log_from_routines (logged runs stay serial and deterministic)"
    | Transposed_b -> "transposed B storage (tb)"
    | Swizzled_operand -> "swizzled operand layout"
    | Pipelined_operand -> "pipelined operand layout (rotating buffer copies)"
    | Accum_prec_diverges { acc; comp } ->
        Printf.sprintf "accumulator residency %s diverges from compute precision %s"
          (Ops.prec_string acc) (Ops.prec_string comp)
    | Prec_not_vector_capable prec ->
        Printf.sprintf "compute precision %s is not vector-capable here" (Ops.prec_string prec)
    | Mixed_operand_compute_precs -> "mixed operand compute precisions"
    | Unfused_narrow_compute_prec -> "unfused accumulation at a narrow compute precision"
    | Not_fused_fma -> "accumulation is not in fused (FMA) form"
    | Requested_geometry_rejected { requested; why } ->
        Printf.sprintf "requested geometry %s: %s" (Register_tile.to_string requested) why
    | Register_file_too_small registers ->
        Printf.sprintf "a %d-register vector file holds no register tile" registers
    | Columns_below_vector_width { n; lanes } ->
        Printf.sprintf "n = %d below the vector width (lanes = %d)" n lanes

  type register_tile_plan = {
    d_store_prec : Ops.prec;
    a_store_prec : Ops.prec;
    b_store_prec : Ops.prec;
    prec : Ops.prec;
    fused : bool;
    geometry : Register_tile.t;
    from_schedule : bool;
  }

  (* Register-tiled CPU rendering (gh-ocannl-469; tinyBLAS/llamafile's [mnpack] and the S4
     micro-kernel shape): the C-tile lives in an RM×RN grid of vector-extension registers across the
     ENTIRE k-loop — per k step: RN B-row vector loads, RM A-element splats, and RM×RN fused-FMA
     updates — loaded from [d] at block entry (the statement's [+=] semantics) and stored back at
     block exit. The geometry — RM rows, RN vector columns, the lane count — is the schedule's to
     carry ([Tile_mma.tile], gh-ocannl-619) and otherwise the renderer's [Register_tile.default]: RM
     = 4; RN up to 3 vector columns on 16-register files (AVX2, SSE), 6 on 32-register files (NEON,
     AVX-512) — [Register_tile.rn_cap] over the backend's [vector_file.registers], tinyBLAS's
     budget. The rows and columns the full passes do not cover are narrower register tiles of the
     same form (gh-ocannl-620, [Register_tile.coverage]): a band of [m mod RM] rows, and a column
     tail of the leftover columns as whole vectors plus one PARTIAL vector — zeros past its width on
     load, only its width stored — so no edge is ever scalar code. (A scalar column cost about a
     vector slot per k step, which made the width a divisibility question and cost 3.6x at n = 512
     on a 48-wide fp16 tile before this.)

     Like the [Vectorized] renderings, the register geometry is keyed off the *compute* precision
     (gh-ocannl-517/575): narrow-storage operands cross the memory boundary through [vec_bridge]
     (vectors) and [convert_precision] (the A splats), and the C-tile accumulates at [comp_prec]
     across the whole k-loop, narrowing once at the store — the same once-per-cell narrowing as
     [try_vectorize_reduce]'s epilogue. Where storage and compute precisions coincide (including
     pure-fp16 on native-arithmetic targets, where [comp_prec] leaves [Half_prec] alone) the bridges
     are the identity memcpys, and for each output element the k-chain runs in serial order with the
     same fused rounding, so the rendering is BITWISE equal to the scalar fallback. A narrow-storage
     rendering instead rounds strictly less often than the fallback's per-k-step narrowing (better,
     never bitwise on inexact values — the gh-ocannl-545 accumulator precedent), so parity tests
     pick narrow-exact inputs. A plain-add (non-FMA) fallback is rendered unfused only under a
     compile that pins contraction off ([B.compiler_contraction_off], gh-ocannl-1457): there the
     serial loop rounds twice by construction, and so does [vec_acc_muladd]. Under any other compile
     [a * b + c] is only maybe-contracted, so the fallback arrives fused
     ({!Low_level.fuse_tile_fallback} in [render_tile_mma], gh-ocannl-998) and the plain form is
     declined — a vector twin could not promise the equality. Emitted under the same lane-0 guard as
     the fallback ([`Vec_extensions] backends render the lane loop serially; GPU backends never take
     this path). *)
  let decide_register_tile ctx ~d ~a ~b ~tb ~m ~n ~tile ~unfused ~fallback :
      (register_tile_plan, register_tile_decline) Result.t =
    (* [cond] names a rule violation: decline (with the per-rule diagnostic, gh-ocannl-479) when it
       holds. Keep the nine [no_test] rules in order so a doubly-declined tile reports the same
       first reason. *)
    let no_test ~decline cond = if cond then Error decline else Ok () in
    let ( let* ) o f = Result.bind o ~f in
    let* () =
      no_test ~decline:Packed_struct_vector_style
        (match B.vector_style with `Vec_extensions -> false | `Packed_struct -> true)
    in
    let* () =
      no_test ~decline:(Vector_bytes_too_small B.vector_file.bytes) (B.vector_file.bytes < 8)
    in
    let* () = no_test ~decline:Debug_log_from_routines (Utils.debug_log_from_routines ()) in
    (* A transposed B ([tb]: [b[j*ldb+l]]) would turn the per-k row vector loads into stride-[ldb]
       gathers — decline it (the scalar fallback handles it; a packing [Stage] with [tile_loops] in
       micro-kernel order normalizes the layout instead). A transposed A ([ta]: [a[l*lda+i]]) costs
       nothing — the A feeds are scalar element loads (splats) either way — so only the index
       arithmetic swaps. *)
    let* () = no_test ~decline:Transposed_b tb in
    (* The C-tile pointers stream rows at the raw leading-dimension stride; a swizzled operand's
       elements are not where row-major arithmetic expects them. *)
    let* () =
      no_test ~decline:Swizzled_operand (List.exists [ fst d; fst a; fst b ] ~f:(is_swizzled ctx))
    in
    (* The register-tiled pointers stream rows from the raw base at row-major arithmetic; a
       pipelined operand's live copy rotates per k-block (gh-487). The scalar fallback and the
       intrinsic arms handle it — their accesses carry the rotation term. *)
    let* () =
      no_test ~decline:Pipelined_operand (List.exists [ fst d; fst a; fst b ] ~f:(is_pipelined ctx))
    in
    let d_tn = fst d in
    let d_store_prec = Lazy.force d_tn.Tn.storage_prec in
    let a_store_prec = Lazy.force (fst a).Tn.storage_prec in
    let b_store_prec = Lazy.force (fst b).Tn.storage_prec in
    let prec = comp_prec d_store_prec in
    (* The C-tile holds the accumulator at [prec] for the whole k extent, so the rendering honors
       the accumulator-width contract only where that IS the residency. Under [Fp16_wide] with
       [narrow_compute_f32 = false], [acc_prec] resolves an f16 destination to f32 while [comp_prec]
       leaves it at half — rendering the tile would accumulate narrowly while every serial rendering
       holds f32, resurrecting the schedule-dependent width gh-ocannl-680 removes (Codex P1 round 1
       on staging PR #477). Decline: the serial fallback then localizes at [acc_prec]. The seeding
       pre-filter asks the same question through [Numerics.cpu_accum_prec], so such a candidate is
       never timed under a tensorized label either. *)
    let* () =
      let acc = acc_prec d_store_prec in
      no_test ~decline:(Accum_prec_diverges { acc; comp = prec }) (not (Ops.equal_prec acc prec))
    in
    let* () = no_test ~decline:(Prec_not_vector_capable prec) (not (B.vector_prec_ok prec)) in
    let* () =
      no_test ~decline:Mixed_operand_compute_precs
        (not
           (Ops.equal_prec (comp_prec a_store_prec) prec
           && Ops.equal_prec (comp_prec b_store_prec) prec))
    in
    (* The fallback carries the arithmetic form (see above). *)
    let rec innermost_set (llc : Low_level.t) =
      match llc with
      | Low_level.For_loop { body; _ } | If { body; _ } -> innermost_set body
      | Seq (x, y) -> ( match innermost_set x with Some _ as r -> r | None -> innermost_set y)
      | Set { tn; llsc; _ } -> Some (tn, llsc)
      | _ -> None
    in
    (* [fused]: the update is an [FMA] (the tile's [vec_acc_fma]); otherwise a plain add of a
       product, rendered unfused ([vec_acc_muladd]) -- only under a contraction-off compile, where
       the fallback arrives plain ([unfused] above), and only at f32/f64: a narrow compute
       precision's scalar spelling is not the vector operators' rounding sequence, so it declines to
       the fallback, which is then the serial loop's own form. *)
    let self_update tn sc =
      match sc with Low_level.Get (tn2, _) -> Tn.equal tn d_tn && Tn.equal tn2 d_tn | _ -> false
    in
    let plain_self_update tn (llsc : Low_level.scalar_t) =
      match llsc with
      | Binop (Ops.Add, (acc, _), (Binop (Ops.Mul, _, _), _))
      | Binop (Ops.Add, (Binop (Ops.Mul, _, _), _), (acc, _)) ->
          self_update tn acc
      | _ -> false
    in
    let* fused =
      match innermost_set fallback with
      | Some (tn, Low_level.Ternop (Ops.FMA, _, _, (acc, _))) when self_update tn acc -> Ok true
      | Some (tn, llsc) when unfused && plain_self_update tn llsc -> (
          match prec with
          | Ops.Single_prec _ | Ops.Double_prec _ -> Ok false
          | _ -> Error Unfused_narrow_compute_prec)
      | _ -> Error Not_fused_fma
    in
    (* The C-tile geometry (gh-ocannl-619): [rm] rows of [rn] vectors of [lanes]. A schedule that
       carries one ([tile]) is honoured exactly or declined — never silently replaced, so a
       candidate the tuner times under a geometry label ran that geometry or the scalar fallback
       (the census says which). Without one, the renderer's own ranking model picks,
       {!Register_tile.default}: ranked against the ACTUAL [n] over the ladder of widths the file
       renders (gh-ocannl-575, gh-ocannl-621), by operand reuse alone now that the columns [bw = rn
       * lanes] does not cover are a narrower vector tile rather than scalar code (gh-ocannl-620);
       the register-pressure cap stays keyed on the MACHINE's register file
       ([vector_file.registers], gh-ocannl-1285), since stepping down does not shrink it. The model
       and the fit rules a request must pass live in [Register_tile], where the sketch seeding
       consults the same functions to propose the alternatives it times. *)
    let elt_bytes = Ops.prec_in_bytes prec in
    let file = B.vector_file in
    let* geometry =
      match tile with
      | Some requested -> (
          match Register_tile.check ~file ~elt_bytes ~m ~n requested with
          | Ok () -> Ok requested
          | Error why -> Error (Requested_geometry_rejected { requested; why }))
      | None -> (
          match Register_tile.default ~file ~elt_bytes ~m ~n with
          | Some t -> Ok t
          | None when Register_tile.rn_cap ~vector_registers:file.registers < 1 ->
              Error (Register_file_too_small file.registers)
          | None -> Error (Columns_below_vector_width { n; lanes = file.bytes / max 1 elt_bytes }))
    in
    Ok
      {
        d_store_prec;
        a_store_prec;
        b_store_prec;
        prec;
        fused;
        geometry;
        from_schedule = Option.is_some tile;
      }

  let emit_register_tile ctx ~operand ~d ~a ~b ~ta ~m ~n ~k ~ldd ~lda ~ldb
      ({ d_store_prec; a_store_prec; b_store_prec; prec; fused; geometry; from_schedule } :
        register_tile_plan) : PPrint.document =
    let open PPrint in
    let { Register_tile.rm; rn; lanes } = geometry in
    let { Register_tile.m_full; n_full; tail_widths } = Register_tile.coverage ~m ~n geometry in
    let bw = rn * lanes in
    let m_tail = m - m_full and n_tail = n - n_full in
    let vtyp, typedef_doc = vec_ext_typ ~prec ~lanes in
    let ctyp = B.typ_of_prec prec in
    let it = B.loop_index_type in
    let _, (d_ptr, ldd, _, _) = operand ldd d in
    let _, (a_ptr, lda, _, _) = operand lda a in
    let _, (b_ptr, ldb, _, _) = operand ldb b in
    (* The A element at (row expression, k expression), honoring [ta]'s storage order: as stored,
       and through the scalar memory-boundary conversion (empty when storage = compute), the same
       [convert_precision] spelling the scalar fallback renders. *)
    let a_raw ~row ~l =
      if ta then Printf.sprintf "tmma_a__[%s * %d + %s]" l lda row
      else Printf.sprintf "tmma_a__[%s * %d + %s]" row lda l
    in
    let row_expr ~i r = Printf.sprintf "(%s + %d)" i r in
    let a_elt ~row ~l =
      let pre, post = B.convert_precision ~from:a_store_prec ~to_:prec in
      pre ^ a_raw ~row ~l ^ post
    in
    (* Vector memory-boundary bridges: identity memcpys when storage = compute, the gh-ocannl-517
       widen/narrow conversions otherwise. *)
    let extra_typedefs = Hashtbl.create (module String) in
    let need_typedef name doc = Hashtbl.set extra_typedefs ~key:name ~data:doc in
    (* Where the A column widens a group of [lanes] rows at once ({!vec_widen_rows_macros}), the
       group's pack call, emitted before its first row, and each row's scalar binding. Rows past the
       pass's last one are padded with a zero element, which no row reads. *)
    let a_rows =
      Option.map (vec_widen_rows_macros ~store_prec:a_store_prec ~prec ~lanes)
        ~f:(fun (pack, row) ->
          let pack_types =
            match a_store_prec with
            | Ops.Bfloat16_prec _ ->
                let u16, u32 = bf16_bit_typedefs ~lanes ~need_typedef in
                [ u16; u32; vtyp ]
            | _ -> [ vtyp ]
          in
          let packed r = Printf.sprintf "tmma_ap_%d__" (r / lanes) in
          let pack_call ~i ~rows r =
            if r % lanes <> 0 then []
            else
              [
                string
                  (Printf.sprintf "%s(%s);" pack
                     (String.concat ~sep:", "
                        ((pack_types @ [ packed r ])
                        @ List.init lanes ~f:(fun l ->
                            if r + l < rows then a_raw ~row:(row_expr ~i (r + l)) ~l:"tmma_l__"
                            else "0"))));
              ]
          in
          let binding ~i r =
            Printf.sprintf "%s(%s, %d, %s)" row (packed r) (r % lanes)
              (a_elt ~row:(row_expr ~i r) ~l:"tmma_l__")
          in
          (pack_call, binding))
    in
    let d_load, d_store = vec_bridge ~store_prec:d_store_prec ~prec ~lanes ~vtyp ~need_typedef in
    let b_load, _ = vec_bridge ~store_prec:b_store_prec ~prec ~lanes ~vtyp ~need_typedef in
    let stmts = separate hardline in
    (* The column groups of one tile pass: (offset from the pass's first column, valid lanes). A
       full pass is [rn] whole vectors; the column tail (gh-ocannl-620) is the leftover columns as
       whole vectors and, last, a PARTIAL one whose lanes past its width read as zero and are not
       stored -- nothing past the extent is touched, and each column's k-chain is the same fused
       serial chain either way. *)
    let full_cols = List.init rn ~f:(fun c -> (c * lanes, lanes)) in
    let tail_cols = List.mapi tail_widths ~f:(fun c width -> (c * lanes, width)) in
    (* One C-tile pass: [rows] rows from the row expression [i], the column groups [cols] from the
       column expression [j] -- the accumulator grid loaded from [d] at entry, the fused k-loop, the
       stores at exit. The row band and the column tail are this same emitter at a smaller grid, so
       every edge is a register tile too, never scalar code. *)
    let pass ~rows ~i ~cols ~j =
      let grid = vec_acc_grid ~prefix:"tmma_c" ~rows ~cols:(List.length cols) in
      let d_mem r off =
        string (Printf.sprintf "tmma_d__[(%s + %d) * %d + %s + %d]" i r ldd j off)
      in
      let per_cell f =
        List.concat (List.init rows ~f:(fun r -> List.mapi cols ~f:(fun c col -> f r c col)))
      in
      let k_body =
        List.mapi cols ~f:(fun c (off, width) ->
            b_load ~width ~dst:(Printf.sprintf "tmma_b_%d__" c)
              ~mem:(string (Printf.sprintf "tmma_b__[tmma_l__ * %d + %s + %d]" ldb j off)))
        @ List.concat
            (List.init rows ~f:(fun r ->
                 let pack, a_scalar =
                   match a_rows with
                   | Some (pack_call, binding) -> (pack_call ~i ~rows r, binding ~i r)
                   | None -> ([], a_elt ~row:(row_expr ~i r) ~l:"tmma_l__")
                 in
                 (* Each row after the first starts behind a scheduling fence, so that aarch64 gcc
                    13 loads its A element where its FMAs use it ([OCANNL_TILE_FENCE] in
                    {!Builtins_cc}, gh-ocannl-1158). *)
                 (if r > 0 then [ string "OCANNL_TILE_FENCE();" ] else [])
                 @ pack
                 @ (string (Printf.sprintf "%s tmma_as_%d__ = %s;" ctyp r a_scalar)
                   ^^ hardline
                   ^^ string (Printf.sprintf "%s tmma_a_%d__ = " vtyp r)
                   ^^ vec_splat ~vtyp ~lanes (Printf.sprintf "tmma_as_%d__" r)
                   ^^ semi)
                   :: List.mapi cols ~f:(fun c _ ->
                       (if fused then vec_acc_fma else vec_acc_muladd)
                         ~prec ~lanes
                         ~dst:grid.(r).(c)
                         ~a:(Printf.sprintf "tmma_a_%d__" r) ~b:(Printf.sprintf "tmma_b_%d__" c))))
      in
      stmts (per_cell (fun r c (off, width) -> d_load ~width ~dst:grid.(r).(c) ~mem:(d_mem r off)))
      ^^ hardline
      ^^ string (Printf.sprintf "for (%stmma_l__ = 0; tmma_l__ < %d; ++tmma_l__) {" it k)
      ^^ nest 2 (hardline ^^ stmts k_body)
      ^^ hardline ^^ string "}" ^^ hardline
      ^^ stmts
           (per_cell (fun r c (off, width) ->
                (* A narrowing store holds temporaries of its own (bf16's rounding is integer
                   arithmetic), and aarch64 gcc 13 interleaves the grid's narrowings until
                   accumulators spill: fence each after the first (gh-ocannl-1158). An identity
                   store is one memcpy and stays unfenced, so gcc still pairs those into [stp]. *)
                let fence =
                  if (r > 0 || c > 0) && not (Ops.equal_prec d_store_prec prec) then
                    string "OCANNL_TILE_FENCE();" ^^ hardline
                  else empty
                in
                fence ^^ d_store ~width ~src:grid.(r).(c) ~mem:(d_mem r off)))
    in
    (* A band of [rows] rows: the full-width passes, then the column tail from [n_full]. *)
    let band ~rows ~i =
      (string
         (Printf.sprintf "for (%stmma_j__ = 0; tmma_j__ + %d <= %d; tmma_j__ += %d) " it bw n bw)
      ^^ brace_block (pass ~rows ~i ~cols:full_cols ~j:"tmma_j__"))
      ::
      (if n_tail = 0 then []
       else [ brace_block (pass ~rows ~i ~cols:tail_cols ~j:(Int.to_string n_full)) ])
    in
    (* The full-height bands, then the row band from [m_full]. *)
    let bands =
      (string
         (Printf.sprintf "for (%stmma_i__ = 0; tmma_i__ + %d <= %d; tmma_i__ += %d) " it rm m rm)
      ^^ brace_block (stmts (band ~rows:rm ~i:"tmma_i__")))
      ::
      (if m_tail = 0 then []
       else [ brace_block (stmts (band ~rows:m_tail ~i:(Int.to_string m_full))) ])
    in
    let body =
      (typedef_doc :: registered_typedefs extra_typedefs)
      @ [
          (* Operand pointers keep their storage element type -- the bridges and the scalar
             conversions cross to the compute precision at each access. *)
          string (Printf.sprintf "%s *tmma_d__ = " (B.typ_of_prec d_store_prec)) ^^ d_ptr ^^ semi;
          string (Printf.sprintf "const %s *tmma_a__ = " (B.typ_of_prec a_store_prec))
          ^^ a_ptr ^^ semi;
          string (Printf.sprintf "const %s *tmma_b__ = " (B.typ_of_prec b_store_prec))
          ^^ b_ptr ^^ semi;
        ]
      @ bands
    in
    let narrow_note =
      let note role sp =
        if Ops.equal_prec sp prec then None
        else Some (Printf.sprintf "%s:%s" role (Ops.prec_string sp))
      in
      match
        List.filter_opt [ note "d" d_store_prec; note "a" a_store_prec; note "b" b_store_prec ]
      with
      | [] -> ""
      | notes -> "; narrow storage bridged: " ^ String.concat ~sep:" " notes
    in
    let geometry_note =
      (* Which decision produced this geometry, for the artifact readers (the schedule's or the
         renderer's default); absent for the default so pre-gh-619 goldens stand. *)
      if from_schedule then "; geometry from the schedule" else ""
    in
    (* How the edges are covered, for the artifact readers and the tests that pin the absence of
       scalar code; absent when the full passes cover the site, so the pre-gh-620 headers stand. *)
    let tail_note =
      let vectors = List.length tail_widths in
      (if n_tail = 0 then ""
       else
         Printf.sprintf "; column tail %d in %d vector%s" n_tail vectors
           (if vectors = 1 then "" else "s"))
      ^ if m_tail = 0 then "" else Printf.sprintf "; row tail %d" m_tail
    in
    note_vector_width ctx ~prec ~lanes;
    string
      (Printf.sprintf
         "{ /* Tile_mma register tiling: %dx%d C-tile of %d-lane %s held across the k-loop (full \
          blocks %dx%d of %dx%d%s)%s%s. */"
         rm rn lanes ctyp m_full n_full m n tail_note narrow_note geometry_note)
    ^^ nest 2 (hardline ^^ stmts body)
    ^^ hardline ^^ string "}"

  (** Cooperative tile-MMA (docs/design/tensorize-mma.md §4). Backends with an [mma_syntax] hook
      emit the intrinsic sequence on every lane; everywhere else (including per-call declines and
      logged runs, which must stay serial and deterministic) the scalar fallback runs once per
      simdgroup, guarded on lane 0 — the lane loop still supplies the launch's threads. *)
  let render_tile_mma ctx ~render_fallback ~d ~a ~b ~ta ~tb ~m ~n ~k ~ldd ~lda ~ldb ~lane ~tile
      ~fallback : PPrint.document =
    let open PPrint in
    let d_tn = fst d in
    (* The fallback's arithmetic form is the backend's compile to settle (gh-ocannl-1457): fused, as
       a tile multiply-accumulate computes, unless the compile pins contraction off -- then the form
       the licence left, which the compiler cannot fuse behind the serial loop's back either. *)
    let unfused = B.compiler_contraction_off () in
    let fallback = if unfused then fallback else Low_level.fuse_tile_fallback ~d:d_tn fallback in
    let fragment_is_active =
      match !(ctx.active_mma_accumulator) with
      | Some (Active_fragment (fragment, _)) | Some (Active_target (fragment, _, _)) ->
          Tn.equal d_tn fragment
      | None -> false
    in
    let memory_target_tn () =
      match !(ctx.active_mma_accumulator) with
      | Some (Active_fragment (fragment, _)) when Tn.equal d_tn fragment -> None
      | Some (Active_target (fragment, target, _)) when Tn.equal d_tn fragment -> Some target
      | _ -> Some d_tn
    in
    let record_mma_store () =
      if !(ctx.render_census_enabled) then
        Option.iter (memory_target_tn ()) ~f:(fun dst ->
            record_store_render ctx dst
              ~reads:(reads_of_uids [ dst.Tn.uid; (fst a).Tn.uid; (fst b).Tn.uid ])
              Store_mma)
    in
    if Set.mem ctx.current_simdgroup_fragments d_tn && not fragment_is_active then (
      (* [Schedule.op_legality] refuses the moves that leave such a statement (gh-ocannl-1342,
         [Schedule.fragment_scope_violations]); this is the backstop for IR that bypassed it. *)
      ctx.unscoped_simdgroup_fragments := Set.add !(ctx.unscoped_simdgroup_fragments) d_tn;
      (declinef ctx)
        "marked simdgroup fragment %s rendered outside its recognized fragment scope; falling back \
         from the intended persistent intrinsic path"
        (Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name d_tn)));
    (* [ld] is the statement's recorded leading-dimension stride for this operand
       ([Tile_mma.ldd]/[lda]/[ldb]) — the minor dim of the tnode's last axis in the plain case, a
       larger stride when interior batch axes sit between the tile roles (gh-ocannl-528). *)
    let operand ld (tn, idcs) =
      let dims = Lazy.force tn.Tn.dims in
      let prec = Lazy.force tn.Tn.storage_prec in
      let ptr_doc, ld, space, layout =
        match !(ctx.active_mma_accumulator) with
        | Some (Active_fragment (fragment, name)) when Tn.equal tn fragment ->
            (string name, ld, `Fragment name, `Plain)
        | Some (Active_target (fragment, _, (ptr, target_ld, space, layout)))
          when Tn.equal tn fragment ->
            (ptr, target_ld, space, (layout :> [ mma_layout | `Decline of string ]))
        | _ ->
            let space : mma_space = ((thread_storage ctx) tn :> mma_space) in
            ( parens
                (string (get_ident tn)
                ^^ string " + "
                (* A pipelined operand tile's pointer carries the read-side buffer rotation (gh-487)
                   — the intrinsic loads then read the current iteration's copy. *)
                ^^ (pp_pipelined_rotation ctx) ~is_write:false tn
                ^^ pp_array_offset (idcs, dims)),
              ld,
              space,
              (operand_layout ctx) tn ~ld ~idcs ~dims )
      in
      (prec, (ptr_doc, ld, space, layout))
    in
    let lane0_guarded body_doc =
      let guarded =
        group (string "if (" ^^ pp_symbol lane ^^ string " == 0) " ^^ brace_block body_doc)
      in
      (* On backends that bind the lane loop in hardware, sibling statements (e.g. the zeroing of
         [d]) execute lane-partitioned: bracket the single-lane fallback in barriers so lane 0
         observes the other lanes' writes, and they its. Uniform by the barrier-strength validation
         [Tile_mma] inherits. Serial renderers need no ordering. *)
      match B.barrier_syntax with
      | Some s -> string s ^^ hardline ^^ guarded ^^ hardline ^^ string s
      | None -> guarded
    in
    let record rendering =
      if ctx.mma_census_enabled then
        ctx.mma_census := (ctx.current_kernel_name, rendering) :: !(ctx.mma_census)
    in
    (* Shape facts for the decline diagnostics: enough to identify the statement and check every
       statically-checkable emission rule by eye. *)
    let describe () =
      let space_str = function
        | `Shared -> "shared"
        | `Device -> "device"
        | `Thread -> "thread"
        | `Fragment _ -> "fragment"
      in
      let layout_str = function
        | `Plain -> ""
        | `Swizzled_b128 -> ",swz128"
        | `Decline reason -> ",unsupported layout: " ^ reason
      in
      let op_str role ld (tn, idcs) =
        let prec, (_, ld, space, layout) = operand ld (tn, idcs) in
        Stdlib.Format.asprintf "%s=%a:%s[ld=%d,%s%s]" role Tn.Debug_name.pp (Tn.debug_name tn)
          (Ops.prec_string prec) ld (space_str space) (layout_str layout)
      in
      Printf.sprintf "%dx%dx%d ta=%b tb=%b %s %s %s" m n k ta tb (op_str "d" ldd d)
        (op_str "a" lda a) (op_str "b" ldb b)
    in
    let fallback_doc () =
      record Mma_scalar_fallback;
      lane0_guarded (render_fallback fallback)
    in
    let fallback_or_tiled () =
      match decide_register_tile ctx ~d ~a ~b ~tb ~m ~n ~tile ~unfused ~fallback with
      | Ok plan ->
          let doc = emit_register_tile ctx ~operand ~d ~a ~b ~ta ~m ~n ~k ~ldd ~lda ~ldb plan in
          record Mma_register_tiled;
          record_mma_store ();
          lane0_guarded doc
      | Error decline ->
          (declinef ctx) "Tile_mma register tiling declined (%s): %s"
            (register_tile_decline_reason decline)
            (describe ());
          (declinef ctx) "Tile_mma renders the lane-0 scalar fallback: %s" (describe ());
          fallback_doc ()
    in
    match B.mma_syntax with
    | _ when Utils.tile_mma_decline_forced () ->
        (* gh-ocannl-1308: the test-only forced decline skips the register tiling and the intrinsics
           alike. Inside a fragment scope [render_mma_fragment_scope] has already declined the
           scope, so the fragment here is the local array. *)
        (declinef ctx)
          "Tile_mma decline forced (OCANNL_TOOL_TEST_FORCE_TILE_MMA_DECLINE): renders the lane-0 \
           scalar fallback: %s"
          (describe ());
        fallback_doc ()
    | None -> fallback_or_tiled ()
    | Some _ when Utils.debug_log_from_routines () ->
        (declinef ctx)
          "Tile_mma intrinsics skipped (debug_log_from_routines: logged runs stay serial and \
           deterministic): %s"
          (describe ());
        fallback_doc ()
    | Some emit -> (
        let d_prec, d_raw = operand ldd d in
        let a_prec, a_raw = operand lda a in
        let b_prec, b_raw = operand ldb b in
        (* Layouts the intrinsic loads have no form for (the element-granularity swizzle; a
           b128-swizzled tile not addressable from its origin) never reach the hook: the scalar
           fallback reads elementwise through the swizzle-aware offsets and stays correct. A
           [`Swizzled_b128] tile addressed from its origin DOES reach it — the arms that own
           [ldmatrix] consume it, the others decline per call (gh-ocannl-481 item 3, D2). *)
        match List.find_map [ d_raw; a_raw; b_raw ] ~f:operand_decline with
        | Some reason ->
            (declinef ctx) "Tile_mma intrinsics declined (%s): %s" reason (describe ());
            fallback_or_tiled ()
        | None -> (
            let d_op = Option.value_exn ~here:[%here] (narrow_operand d_raw) in
            let a_op = Option.value_exn ~here:[%here] (narrow_operand a_raw) in
            let b_op = Option.value_exn ~here:[%here] (narrow_operand b_raw) in
            (* Here — and only here — the a/b tile addresses are renderable, so this site both asks
               the hook and applies the emission it returns. *)
            let a_ptr_doc, a_src = (operand_ptr a_op, operand_source a_op) in
            let b_ptr_doc, b_src = (operand_ptr b_op, operand_source b_op) in
            match emit ~d_prec ~a_prec ~b_prec ~ta ~tb ~m ~n ~k ~d:d_op ~a:a_src ~b:b_src with
            | Some emission ->
                (* An input operand is never a fragment: only [d] is ever addressed as one. *)
                let place ((_, space, layout) : mma_source) =
                  match space with
                  | (`Device | `Shared | `Thread) as space -> Some (space, layout)
                  | `Fragment _ -> None
                in
                let scope =
                  match d_op with
                  | _, _, `Fragment _, _ -> Backend_intf.Mma_fragment_scope
                  | _, _, (`Device | `Shared | `Thread), _ -> Backend_intf.Mma_per_statement
                in
                let uses_ldmatrix =
                  match (place a_src, place b_src) with
                  | Some a, Some b ->
                      let a_ldm, b_ldm =
                        B.mma_operand_loads ~a_prec ~b_prec ~d_prec ~scope ~ta ~tb ~a ~b
                      in
                      a_ldm || b_ldm
                  | _ -> false
                in
                record (if uses_ldmatrix then Mma_intrinsics_ldmatrix else Mma_intrinsics);
                record_mma_store ();
                (if ctx.mma_census_enabled then
                   let mma_accum_prec =
                     match B.mma_arm ~a_prec ~b_prec ~d_prec ~scope with
                     | Some arm -> arm.Backend_intf.arm_accumulator
                     | None -> d_prec
                   in
                   ctx.mma_emitted_census :=
                     {
                       mma_a_prec = a_prec;
                       mma_b_prec = b_prec;
                       mma_d_prec = d_prec;
                       mma_accum_prec;
                       mma_tf32 = (Numerics.get ()).Numerics.tf32_matmuls;
                     }
                     :: !(ctx.mma_emitted_census));
                ctx.emitted_mma_triples := (d_prec, a_prec, b_prec) :: !(ctx.emitted_mma_triples);
                emission ~a_ptr:a_ptr_doc ~b_ptr:b_ptr_doc
            | None ->
                (declinef ctx) "Tile_mma intrinsics declined by the backend hook: %s" (describe ());
                fallback_or_tiled ()))

  (* --- Shared analysis for the explicit-SIMD ([Vectorized]) and warp-shuffle ([Workgroup_reduce])
     renderings below. --- *)

  let mentions_comp ({ i; _ } : loop_ctx) = Indexing.axis_index_mentions_symbol i

  (* --- The accumulator-width decision of this level (gh-ocannl-754), shared by the warp-shuffle
     ([Workgroup_reduce]), SIMD-grid ([Vectorized]) and localizing-serial renderings below. ONE
     analysis: {!Low_level.peel_accum_nest} over the level's body, then the declines the serial
     rendering applies to the base it reaches. A rendering that holds the accumulator at the
     residency across the level may do so exactly where this says the serial rendering localizes
     ([pinned = None]), and must keep the storage cell's width where it says the serial rendering
     declines. The previous arrangement — a single-statement recognizer for the shuffle and the
     grid, the peel for the serial form, and one shared predicate patching the one disagreement that
     had been noticed — kept the two agreeing by maintenance; deriving the shuffle's and the grid's
     answer from the same call makes the agreement structural. --- *)

  (** A hardware-annotated reduction loop this backend serializes (no hardware index for its slot)
      is a serial level like any other — without this, retyping an INNER reduction axis to
      [Workgroup_reduce] on cc would stop the peel and narrow the accumulator once per remaining
      outer iteration. *)
  let serialized_hardware ctx index = function
    | Low_level.Workgroup_reduce -> (
        match find_hardware_axis ctx index with
        | Some a -> Option.is_none (bound_register a)
        | None -> false)
    | _ -> false

  (** The peel census (gh-ocannl-733) records what this site DECIDED, not merely what it rendered.
      Only accumulating levels are censused: elsewhere localization was never a question, and the
      entries would drown the reductions. *)
  let record_peel_site ctx loop site =
    if loop.censusing then ctx.peel_census := (ctx.current_kernel_name, site) :: !(ctx.peel_census)

  (** The localized rendering re-renders the peeled levels INSIDE the scope it just minted, and
      those re-visits refuse (the base is a [Set_local] by then) — censusing them would report
      refusals for levels that localized. Collection is suspended for the recursive render, and
      nothing genuine hides behind that: the peel descends single-statement levels down to the
      accumulation base, so the scope body holds no other site. *)
  let without_census ctx f =
    let saved = !(ctx.peel_census_enabled) in
    ctx.peel_census_enabled := false;
    Exn.protect ~f ~finally:(fun () -> ctx.peel_census_enabled := saved)

  (** [?body]: the warp-shuffle rendering asks about the body with its synthetic launch guard
      stripped, which is vacuous with respect to the level's own iteration space. *)
  let decide_accum_width ctx ({ i; from_; to_; body; _ } : loop_ctx) ?(body = body) () : accum_width
      =
    (* The decision itself — the peel and every decline — is {!Low_level.decide_accum_width}'s, the
       one owner [Schedule.Privatize] asks too (gh-ocannl-1151); this level supplies the
       serialized-slot predicate and the routine's loop ranges, and turns the peel's report into the
       census verdict. *)
    match
      Low_level.decide_accum_width ~extra_level:(serialized_hardware ctx)
        ~dominating_guards:ctx.dominating_accum_guards ~loop_ranges:ctx.current_loop_ranges ~index:i
        ~from_ ~to_ body
    with
    | Low_level.Accum_not_a_nest refusal -> Accum_not_a_nest refusal
    | Low_level.Accum_base
        { tn; idcs; base; debug; rebuild; report = { levels; guards; refusal = _ }; pinned } ->
        (* [+ 1]: the peel is asked of this level's BODY, so a scope spans one more level than it
           reports — the one being rendered here. *)
        let verdict = { levels = levels + 1; guards } in
        Accum_base { tn; idcs; base; debug; rebuild; verdict; pinned }

  (** The single accumulation statement at THIS level, as the warp-shuffle and SIMD renderings need
      it: the peel reached a raw update with no level or guard in between. *)
  let statement_accumulation (decision : accum_width) : statement_accum option =
    match decision with
    | Accum_base
        {
          tn;
          idcs;
          base = `Update llsc;
          verdict = { levels = 1; guards = [] } as verdict;
          pinned;
          _;
        } ->
        Option.map (Low_level.accum_update_parts ~tn ~idcs llsc) ~f:(fun (op, contrib) ->
            {
              sa_tn = tn;
              sa_idcs = idcs;
              sa_op = op;
              sa_contrib = contrib;
              sa_verdict = verdict;
              sa_pinned = pinned;
            })
    | Accum_base _ | Accum_not_a_nest _ -> None

  (** Whether a rendering that holds a statement's accumulator at the residency may take it even
      though the decision pinned it to storage: only where the residency IS the storage width, so
      there is no width to change — at f32/f64 storage, and on every backend that does not widen
      this precision, an RNG-bearing reduction shuffles or vectorizes exactly as it did before
      gh-ocannl-682. *)
  let residency_is_storage tn =
    let store_prec = Lazy.force tn.Tn.storage_prec in
    Ops.equal_prec (acc_prec store_prec) store_prec

  (** What a rendering that took the statement records: the width DECISION, not the form. *)
  let width_site (sa : statement_accum) =
    match sa.sa_pinned with
    | None -> Peel_ceded sa.sa_verdict
    | Some skip -> Peel_not_attempted skip

  let rec scalar_mentions loop (llsc : Low_level.scalar_t) =
    match llsc with
    (* Scope-local bodies could bind or mention the index in statement position; conservatively
       ineligible. *)
    | Low_level.Local_scope _ | Get_local _ -> raise Vectorization_declined
    | other ->
        Low_level.exists_scalar_children
          ~stmt:(fun _ -> false)
          ~scalar:(scalar_mentions loop) ~idx:(mentions_comp loop) other

  let contiguous ({ i; _ } as loop) idcs =
    let n = Array.length idcs in
    n > 0
    && Array.for_alli idcs ~f:(fun p idx -> p = n - 1 || not ((mentions_comp loop) idx))
    &&
    match idcs.(n - 1) with
    | Indexing.Iterator s -> Indexing.equal_symbol s i
    | Indexing.Affine { symbols; _ } ->
        List.for_all symbols ~f:(fun (c, s) -> (not (Indexing.equal_symbol s i)) || c = 1)
        && List.count symbols ~f:(fun (_, s) -> Indexing.equal_symbol s i) = 1
    | _ -> false

  let check_read ~written tn idcs =
    match Hashtbl.find written tn.Tn.uid with
    | Some w_idcs ->
        if not (Array.equal Indexing.equal_axis_index w_idcs idcs) then raise Vectorization_declined
    | None -> ()

  let rec no_written_reads ~written (llsc : Low_level.scalar_t) =
    let check_node tn = if Hashtbl.mem written tn.Tn.uid then raise Vectorization_declined in
    match llsc with
    | Low_level.Get (tn, _) | Get_merge_buffer (tn, _) -> check_node tn
    | Get_dynamic { tn; dyn_value = idx, _; _ } ->
        check_node tn;
        no_written_reads ~written idx
    | Local_scope _ | Get_local _ -> raise Vectorization_declined
    | Constant _ | Constant_bits _ | Embed_index _ -> ()
    | (Round_read _ | Unop _ | Binop _ | Ternop _) as other ->
        Low_level.fold_scalar_children
          ~stmt:(fun () _ -> ())
          ~scalar:(fun () sc -> no_written_reads ~written sc)
          ~init:() other

  type loop_render = {
    stmt : render_ctx -> in_loop:bool -> Low_level.t -> PPrint.document;
    scalar : render_ctx -> Ops.prec -> Low_level.scalar_t -> local_def list * PPrint.document;
  }

  let body_doc ctx ~render ({ i; body; _ } : loop_ctx) ?(body = body) () =
    let open PPrint in
    let doc = render.stmt ctx ~in_loop:true body in
    if Utils.debug_log_from_routines () then index_trace i ^^ hardline ^^ doc else doc

  let serial_loop ctx ~render ?(leading_doc = PPrint.empty) ?(rendering = Render_serial)
      ({ i; from_; to_; body; _ } as loop) () : rendered_loop =
    let open PPrint in
    render_loop ctx loop rendering (fun () ->
        (* gh-490 guard-fusion peephole: a body-wrapping symbolic-extent guard [if (i < s)] (with
           [s] a kernel parameter, not an enclosing loop index) hoists into the loop header as [i <=
           to_ && i < s]. The iteration variable is monotone, so once the guard fails it stays
           false: exiting the loop is equivalent to skipping the remaining iterations. *)
        let fused =
          match body with
          | If
              {
                cond =
                  ( Binop
                      ( Ops.Cmplt,
                        (Embed_index (Indexing.Iterator i'), _),
                        (Embed_index (Indexing.Iterator s), _) ),
                    _ );
                body = inner;
              }
            when Indexing.equal_symbol i' i
                 && not (List.mem !(ctx.serial_loop_stack) s ~equal:Indexing.equal_symbol) ->
              Some (s, inner)
          | _ -> None
        in
        let guard_doc =
          match fused with
          | None -> empty
          | Some (s, _) -> string " && " ^^ pp_symbol i ^^ string " < " ^^ pp_symbol s
        in
        let header =
          string ("for (" ^ B.loop_index_type)
          ^^ pp_symbol i ^^ string " = " ^^ PPrint.OCaml.int from_ ^^ semi ^^ space ^^ pp_symbol i
          ^^ string " <= " ^^ PPrint.OCaml.int to_ ^^ guard_doc ^^ semi ^^ space ^^ string "++"
          ^^ pp_symbol i ^^ string ")"
        in
        ctx.serial_loop_stack := i :: !(ctx.serial_loop_stack);
        let body_ir = body in
        let body =
          Exn.protect
            ~f:(fun () -> (body_doc ctx ~render loop) ?body:(Option.map fused ~f:snd) ())
            ~finally:(fun () -> ctx.serial_loop_stack := List.tl_exn !(ctx.serial_loop_stack))
        in
        (* gh-487 phase 2: the rotor loop of async-staged pipelined tiles opens each iteration with
           wait-then-barrier — the calling thread's outstanding copies (the prefetch issued one
           iteration back, or the prologue) complete, then the barrier publishes them to the
           workgroup before the compute's reads. When the IR body still opens with its own
           [Workgroup_barrier] (un-elided form), only the wait is prepended; when
           [Schedule.elide_staged_barriers] dropped that opener against the previous iteration's
           trailing [Tile_mma] bracket — sound for synchronous stores, which that bracket publishes
           — the async arm re-inserts it, since a barrier BEFORE the wait publishes nothing (and the
           intrinsic's leading bracket cannot be relied on: the fragment-scope form opens it once
           outside the loop, not per iteration). *)
        let async_prefix =
          match B.async_copy with
          | Some ac
            when Map.existsi ctx.current_pipelined ~f:(fun ~key ~data ->
                     Set.mem ctx.current_async_tiles key
                     && Indexing.equal_symbol data.Low_level.pt_rotor i) ->
              let rec first_real = function
                | (Low_level.Noop | Low_level.Comment _) :: tl -> first_real tl
                | hd :: _ -> Some hd
                | [] -> None
              in
              let has_leading_barrier =
                match first_real (Low_level.flat_lines [ body_ir ]) with
                | Some Low_level.Workgroup_barrier -> true
                | _ -> false
              in
              string ac.ac_wait_all ^^ hardline
              ^^
              if has_leading_barrier then empty
              else string (Option.value_exn B.barrier_syntax) ^^ hardline
          | _ -> empty
        in
        let pragma_doc =
          if not (PPrint.is_empty leading_doc) then leading_doc
          else
            match B.barrier_loop_nounroll_pragma with
            | Some pragma
              when to_ > from_
                   && Low_level.contains_barrier body_ir
                   && Low_level.contains_if body_ir ->
                string pragma ^^ hardline
            | _ -> empty
        in
        pragma_doc ^^ group (header ^^ space ^^ brace_block (async_prefix ^^ body)))

  (* [fallback] renders the loop when the backend binds no hardware register for it — the dispatch
     passes the gh-ocannl-639 widening-then-serial fallback, so a hardware-annotated reduction
     serialized for lack of a hardware index (cc's [Workgroup_reduce] among others) keeps the same
     accumulator width as the [Serial] spelling of the same loop. *)
  let hardware_binding ctx ~render ({ i; _ } as loop) ?(fallback = serial_loop ctx ~render loop)
      kind : rendered_loop =
    let open PPrint in
    let axis_info = hardware_axis_exn ctx i in
    let slot = axis_info.Low_level.ha_slot in
    (* Grid slots [>= 2] fold onto the hardware [.z] register (gh-ocannl-643, the [Low_level]
       hardware-axis section comment): the loop binds [(z / stride) % cap], with the divisor/modulo
       omitted where trivial — a lone slot-2 loop renders the bare register exactly as before the
       fold existed; [bound_register] asks the backend for the folded slot. *)
    let fold =
      match kind with
      | `Grid when slot >= 2 -> Some (Low_level.grid_fold ctx.current_hardware_axes ~slot)
      | _ -> None
    in
    match bound_register { axis_info with ha_kind = kind } with
    | None -> fallback ()
    | Some reg ->
        render_loop ctx loop (Render_hardware_binding kind) (fun () ->
            let cast = "(" ^ String.strip B.loop_index_type ^ ")" in
            let expr =
              match fold with
              | None | Some (1, None) -> cast ^ reg
              | Some (stride, cap) ->
                  let e = cast ^ reg in
                  let e = if stride > 1 then e ^ " / " ^ Int.to_string stride else e in
                  Option.value_map cap ~default:e ~f:(fun c -> e ^ " % " ^ Int.to_string c)
            in
            let binding =
              string ("const " ^ B.loop_index_type) ^^ pp_symbol i ^^ string (" = " ^ expr ^ ";")
            in
            group (brace_block (binding ^^ hardline ^^ (body_doc ctx ~render loop) ())))

  let parallel_grid_loop ctx ~render ({ i; to_; _ } as loop) () : rendered_loop =
    let open PPrint in
    (* Pool-backed Grid rendering (gh-ocannl-164): contiguous chunks of the grid extent execute on
       the process-global native pool ([dispatch_apply] / OpenMP); [Workgroup] loops and nested
       [Grid] loops stay serial inside a chunk. Eligibility (including [from_ = 0]) was established
       by [collect_parallel_grid]. *)
    let extent = to_ + 1 in
    let target = min B.parallel_grid_chunks extent in
    let grain = (extent + target - 1) / target in
    let nchunks = (extent + grain - 1) / grain in
    render_loop ctx loop
      (Render_parallel_grid { chunks = nchunks })
      (fun () ->
        let it = B.loop_index_type in
        let ident = symbol_ident i in
        let chunk_d, lo_d, hi_d = grid_chunk_derivations in
        let chunk = derived_name chunk_d ident
        and lo = derived_name lo_d ident
        and hi = derived_name hi_d ident in
        let decls =
          string (Printf.sprintf "const %s%s = (%s)(%s * %d);" it lo (String.strip it) chunk grain)
          ^^ hardline
          ^^ string
               (Printf.sprintf "const %s%s = %s + %d <= %d ? %s + %d : %d;" it hi lo grain extent lo
                  grain extent)
        in
        (* Locals privatized to this loop's symbol (see [parallel_grid_safe]): block-scope arrays
           inside the chunk body, one copy per chunk -- iterations rewrite them wholly before
           reading, so per-chunk storage matches the serial semantics. Filtered to the locals this
           occurrence's body actually accesses (exact when sibling copies of a symbol differ, e.g.
           [full_block_split]). Past the chunk's stack budget they are heap arrays, one allocation
           per chunk, freed when the chunk ends (gh-ocannl-1669). *)
        let privatized =
          match Map.find ctx.current_grid_private i with
          | None -> []
          | Some all_priv ->
              let body_locals = Hash_set.create (module Int) in
              iter_local_accesses loop.body
                ~access:(fun ~write:_ ~kind:_ tn _ -> Hash_set.add body_locals tn.Tn.uid)
                ~on_stmt:(fun _ -> ());
              List.filter all_priv ~f:(fun tn -> Hash_set.mem body_locals tn.Tn.uid)
        in
        let heap = heap_locals ~budget:chunk_stack_locals_bytes privatized in
        let decls =
          let zero_init tn =
            Hashtbl.find ctx.current_traced_store tn
            |> Option.value_map ~default:false ~f:(fun node ->
                node.Low_level.zero_initialized_by_code)
          in
          List.fold privatized ~init:decls ~f:(fun acc tn ->
              acc ^^ hardline
              ^^ local_array_decl ~heap:(Set.mem heap tn) ~typ:(local_array_type ctx tn)
                   ~zero_init:(zero_init tn) tn)
        in
        let inner =
          string (Printf.sprintf "for (%s%s = %s; %s < %s; ++%s)" it ident lo ident hi ident)
          ^^ space
          ^^ brace_block ((body_doc ctx ~render loop) ())
          ^^ concat_map
               (fun tn -> hardline ^^ heap_local_free tn)
               (List.filter privatized ~f:(Set.mem heap))
        in
        let comment =
          string
            (Printf.sprintf "/* Pool-backed Grid rendering: %d chunks of up to %d. */" nchunks grain)
        in
        match B.parallel_grid_syntax with
        | `Dispatch ->
            comment ^^ hardline
            ^^ string
                 (Printf.sprintf "dispatch_apply((size_t)%d, DISPATCH_APPLY_AUTO, ^(size_t %s) {"
                    nchunks chunk)
            ^^ nest 2 (hardline ^^ decls ^^ hardline ^^ inner)
            ^^ hardline ^^ string "});"
        | `Openmp ->
            comment ^^ hardline
            ^^ string "#pragma omp parallel for schedule(static)"
            ^^ hardline
            ^^ string (Printf.sprintf "for (%s%s = 0; %s < %d; ++%s)" it chunk chunk nchunks chunk)
            ^^ space
            ^^ brace_block (decls ^^ hardline ^^ inner)
        | `None -> assert false)

  let uniform_scalar ctx ~scalar ~written prec llsc =
    let open PPrint in
    (* Uniform across lanes: a read of a stored node cannot equal its (index-mentioning) store
       vector, so reject those; then render as a plain scalar (vector-scalar arithmetic splats; in
       the packed style the scalar participates per lane). *)
    no_written_reads ~written llsc;
    let local_defs, sdoc = scalar ctx prec llsc in
    if has_definitions local_defs then raise Vectorization_declined;
    parens sdoc

  (* The [`Vec_extensions] expression renderer shared by the elementwise ([try_vectorize]) and
     reduction ([try_vectorize_reduce]) renderings. Emitted binding statements accumulate through
     [emit]; [written] maps written nodes to their store index vectors — every read of a written
     node must use that exact vector (vector semantics evaluates all lanes' loads before the store,
     so cross-lane flow would reorder against the serial loop). *)
  let vec_ext_machinery ctx ~scalar loop ~prec ~lanes ~vtyp ~written ~emit ~fresh ~need_typedef =
    let open PPrint in
    let vload tn idcs =
      (* A swizzled layout breaks row-major contiguity within a row. *)
      if (is_swizzled ctx) tn || (is_pipelined ctx) tn then raise Vectorization_declined;
      if not ((contiguous loop) idcs) then raise Vectorization_declined;
      check_read ~written tn idcs;
      record_read_render ctx tn;
      let name = fresh "vget" in
      let offset = pp_array_offset (idcs, Lazy.force tn.Tn.dims) in
      let store_prec = Lazy.force tn.Tn.storage_prec in
      let load, _store = vec_bridge ~store_prec ~prec ~lanes ~vtyp ~need_typedef in
      emit (load ~width:lanes ~dst:name ~mem:(string (get_ident tn) ^^ brackets offset));
      name
    in
    let rec vec_expr (llsc : Low_level.scalar_t) (p : Ops.prec) : PPrint.document =
      let rounds = match llsc with Round_read _ -> true | _ -> false in
      if not ((scalar_mentions loop) llsc) then (uniform_scalar ctx ~scalar) ~written prec llsc
        (* A rounding's target says what it rounded to, not where it computes. *)
      else if (not rounds) && not (Ops.equal_prec (comp_prec p) prec) then
        raise Vectorization_declined
      else
        match llsc with
        | Low_level.Get (tn, idcs) ->
            (* Narrow storage is admissible: [vload] widens it into the compute vector. What is not
               is a node whose arithmetic would run at another width. *)
            if not (Ops.equal_prec (comp_prec (Lazy.force tn.Tn.storage_prec)) prec) then
              raise Vectorization_declined;
            string (vload tn idcs)
        | Round_read (Read_get (tn, idcs), t) ->
            (* gh-ocannl-1975: through [t]'s own storage bridge, so the lanes round as the scalar
               remainder does. A source computing at another width stays serial: narrowing it
               through this vector's precision would be two steps (gh-ocannl-1956). *)
            if not (Ops.equal_prec (comp_prec (Lazy.force tn.Tn.storage_prec)) prec) then
              raise Vectorization_declined;
            let held = fresh "vround" and rounded = fresh "vget" in
            let load, store = vec_bridge ~store_prec:t ~prec ~lanes ~vtyp ~need_typedef in
            let mem = string held ^^ string "[0]" in
            emit (string (Printf.sprintf "%s %s[%d];" (B.typ_of_prec t) held lanes));
            emit (store ~width:lanes ~src:(vload tn idcs) ~mem);
            emit (load ~width:lanes ~dst:rounded ~mem);
            string rounded
        | Binop (op, (a, pa), (b, pb)) ->
            let inf =
              match op with
              | Ops.Add -> " + "
              | Sub -> " - "
              | Mul -> " * "
              | Div -> " / "
              | _ -> raise Vectorization_declined
            in
            (* gh-ocannl-1974: the second operand's loads are numbered and emitted first, spelled
               (OCaml's unspecified argument evaluation, as it runs in practice). *)
            let db = vec_expr b pb in
            let da = vec_expr a pa in
            parens (da ^^ string inf ^^ db)
        | Ternop (Ops.FMA, (a, pa), (b, pb), (c, pc)) ->
            (* Fused, matching the scalar path's [fmaf]/[fma] single rounding (the simplifier
               synthesizes [FMA] from mul-add trees, so this is the hot case). A plain [a * b + c]
               would be only maybe-contracted, so vector lanes could differ from the serial
               remainder loop and twin. Operands bind to vector temps (lane-uniform ones splat
               explicitly: vector = scalar init is invalid). *)
            let bind llsc p =
              let name = fresh "vfop" in
              emit (string (vtyp ^ " " ^ name ^ " = ") ^^ vec_operand llsc p ^^ semi);
              name
            in
            let na = bind a pa in
            let nb = bind b pb in
            let nc = bind c pc in
            let nr = fresh "vfma" in
            emit (string (vtyp ^ " " ^ nr ^ " = ") ^^ string nc ^^ semi);
            emit (vec_acc_fma ~prec ~lanes ~dst:nr ~a:na ~b:nb);
            string nr
        | Unop (Ops.Identity, (a, pa)) -> vec_expr a pa
        | Unop (Ops.Neg, (a, pa)) -> parens (string "-" ^^ vec_expr a pa)
        | _ -> raise Vectorization_declined
    and vec_operand (llsc : Low_level.scalar_t) (p : Ops.prec) : PPrint.document =
      (* A vector-typed rendering even for lane-uniform values: initializers and builtin arguments
         need a vector, where the implicit vector-scalar splat of binary operators does not
         apply. *)
      if (scalar_mentions loop) llsc then vec_expr llsc p
      else
        (* Bound to a scalar temp first: [vec_splat] repeats its argument per lane, and this one can
           be a memory load. Emitted here, hence before the vector declaration the caller wraps
           around this expression. *)
        let sname = fresh "vunif" in
        emit
          (string (B.typ_of_prec prec ^ " " ^ sname ^ " = ")
          ^^ (uniform_scalar ctx ~scalar) ~written prec llsc
          ^^ semi);
        vec_splat ~vtyp ~lanes sname
    in
    (vec_expr, vec_operand)

  let emit_vec_extensions ctx ~scalar loop ~prec ~lanes ~written ~emit ~fresh sets =
    let open PPrint in
    let extra_typedefs = Hashtbl.create (module String) in
    let need_typedef name doc = Hashtbl.set extra_typedefs ~key:name ~data:doc in
    let vtyp, typedef_doc = vec_ext_typ ~prec ~lanes in
    let _vec_expr, vec_operand =
      (vec_ext_machinery ctx ~scalar loop) ~prec ~lanes ~vtyp ~written ~emit ~fresh ~need_typedef
    in
    let recorded_sets =
      List.map sets ~f:(fun (tn, idcs, llsc) ->
          if (is_swizzled ctx) tn || (is_pipelined ctx) tn then raise Vectorization_declined;
          if not ((contiguous loop) idcs) then raise Vectorization_declined;
          let rhs, emitted_reads = capture_stmt_reads ctx (fun () -> vec_operand llsc prec) in
          let vname = fresh "vset" in
          emit (string (vtyp ^ " " ^ vname ^ " = ") ^^ rhs ^^ semi);
          let store_prec = Lazy.force tn.Tn.storage_prec in
          let _load, store = vec_bridge ~store_prec ~prec ~lanes ~vtyp ~need_typedef in
          emit
            (store ~width:lanes ~src:vname
               ~mem:
                 (string (get_ident tn) ^^ brackets (pp_array_offset (idcs, Lazy.force tn.Tn.dims))));
          (tn, llsc, emitted_reads))
    in
    ( separate hardline (typedef_doc :: registered_typedefs extra_typedefs) ^^ hardline,
      recorded_sets )

  (* GPU 128-bit packed loads/stores (gh-ocannl-463; llm.c's Packed128): the backend's aligned pack
     aggregate is loaded/stored via [reinterpret_cast] — one 128-bit memory transaction — while the
     arithmetic stays scalar in a per-lane loop over the pack's [.v] payload (per-lane [fmaf]/[fma]
     keeps the serial path's rounding). Sound only at provably lane-aligned offsets of
     device-resident buffers, hence the extra eligibility checks. [packed_prec_ok] in
     [try_vectorize] already established that the pack type exists. *)
  let emit_packed_struct ctx ~scalar ({ i; _ } as loop) ~prec ~lanes ~written ~emit ~fresh sets =
    let open PPrint in
    let vtyp = B.vec_typ_of_prec ~length:lanes prec in
    (* The flat offset must stay a lane multiple whenever the loop index is one: components before
       the last contribute stride multiples of [dims.(n - 1)], so the last dimension must be a lane
       multiple (unless the access is 1-D), and the last component's constant offset and non-index
       coefficients must be lane multiples. Buffer bases and pool offsets are [Ops.buffer_alignment
       >= 16] aligned, so lane-multiple element offsets are 16-byte-aligned addresses. *)
    let lane_aligned tn idcs =
      let dims = Lazy.force tn.Tn.dims in
      let n = Array.length idcs in
      n > 0
      && (n = 1 || dims.(n - 1) % lanes = 0)
      &&
      match idcs.(n - 1) with
      | Indexing.Iterator _ -> true
      | Indexing.Affine { symbols; offset } ->
          offset % lanes = 0
          && List.for_all symbols ~f:(fun (c, s) -> Indexing.equal_symbol s i || c % lanes = 0)
      | Indexing.Fixed_idx _ | Indexing.Sub_axis | Indexing.Concat _ -> false
    in
    let eligible tn idcs =
      (contiguous loop) idcs
      && lane_aligned tn idcs
      && Poly.equal ((thread_storage ctx) tn) `Device
      && (not ((is_swizzled ctx) tn))
      && not ((is_pipelined ctx) tn)
    in
    let vload tn idcs =
      if not (eligible tn idcs) then raise Vectorization_declined;
      check_read ~written tn idcs;
      record_read_render ctx tn;
      let name = fresh "vget" in
      emit
        (string
           (Printf.sprintf "const %s %s = *reinterpret_cast<%sconst %s*>(&" vtyp name
              B.buffer_prefix vtyp)
        ^^ string (get_ident tn)
        ^^ brackets (pp_array_offset (idcs, Lazy.force tn.Tn.dims))
        ^^ string ");");
      name
    in
    let lane_var = "ocannl_l__" in
    (* One lane of the loop body, rendered by [pp_scalar]'s own operator arms ([pp_scalar_op],
       gh-ocannl-1295) with pack lanes as the operands that mention the loop: the same syntax hooks
       with the backend's widening (Metal's half [pow] and [exp]), the same integer-power helper (a
       [powi] in the packed main loop against a [pow] in the serial remainder would differ),
       projections showing their selected operand alone, and no contraction the serial path does not
       make (an [FMA] here is one the lowering synthesized under [fp_contract]). So packing cannot
       change a value. Two cases decline before reaching the shared arms: a heterogeneous operator
       (a [Where]'s condition, the uniform-lane extraction) keeps its operands at their own
       precision, which a pack of [prec] lanes cannot hold; and a pack load reads the whole pack
       before the lane loop, so an operand evaluated only conditionally -- a [Where] arm, the gated
       operand of a [Gated_second] operator -- may not mention the loop, or a guarded read (possibly
       out of bounds, the guard's whole point) would become unconditional. Loop-free subexpressions
       keep rendering inline, gates and all, through [uniform_scalar]. *)
    let rec lane_expr (llsc : Low_level.scalar_t) : PPrint.document =
      if not ((scalar_mentions loop) llsc) then (uniform_scalar ctx ~scalar) ~written prec llsc
      else
        match llsc with
        | Low_level.Get (tn, idcs) ->
            if not (Ops.equal_prec (Lazy.force tn.Tn.storage_prec) prec) then
              raise Vectorization_declined;
            string (vload tn idcs ^ ".v[" ^ lane_var ^ "]")
        | Binop (op, _, (b, _))
          when (match Ops.binop_conditionality op with
                 | Ops.Gated_second -> true
                 | Ops.Both_operands | Ops.Only_first | Ops.Only_second -> false)
               && (scalar_mentions loop) b ->
            raise Vectorization_declined
        | Binop (op, _, _) when not (Ops.is_homogeneous_prec_binop op) ->
            raise Vectorization_declined
        | Unop (op, _) when not (Ops.is_homogeneous_prec_unop op) -> raise Vectorization_declined
        | Ternop (op, _, _, _) when not (Ops.is_homogeneous_prec_ternop op) ->
            raise Vectorization_declined
        | Binop _ | Unop _ | Ternop _ ->
            let _no_defs, doc =
              pp_scalar_op ~serial_loop_kernel:ctx.serial_loop_kernel
                ~capture_reads:(capture_expr_reads ctx) ~operand:lane_operand prec llsc
            in
            doc
        | Local_scope _ | Get_local _ | Get_merge_buffer _ | Get_dynamic _ | Round_read _
        | Embed_index _ | Constant _ | Constant_bits _ ->
            (* [Embed_index] of the loop would need the lane's own index, not the pack's. *)
            raise Vectorization_declined
    and lane_operand p llsc =
      (* Every operator reaching [pp_scalar_op] here is homogeneous, so it asks for its operands at
         [prec]: anything else would be a pack of the wrong width. *)
      if not (Ops.equal_prec p prec) then raise Vectorization_declined;
      ([], lane_expr llsc)
    in
    let recorded_sets =
      List.map sets ~f:(fun (tn, idcs, llsc) ->
          if not (eligible tn idcs) then raise Vectorization_declined;
          let rhs, emitted_reads = capture_stmt_reads ctx (fun () -> lane_expr llsc) in
          let vname = fresh "vset" in
          emit (string (vtyp ^ " " ^ vname ^ ";"));
          emit
            (string
               (Printf.sprintf "for (int %s = 0; %s < %d; ++%s) { %s.v[%s] = " lane_var lane_var
                  lanes lane_var vname lane_var)
            ^^ rhs ^^ string "; }");
          emit
            (string (Printf.sprintf "*reinterpret_cast<%s%s*>(&" B.buffer_prefix vtyp)
            ^^ string (get_ident tn)
            ^^ brackets (pp_array_offset (idcs, Lazy.force tn.Tn.dims))
            ^^ string (") = " ^ vname ^ ";"));
          (tn, llsc, emitted_reads))
    in
    (empty, recorded_sets)

  (* Explicit SIMD rendering of a [Vectorized] loop via GCC/Clang vector extensions (portable across
     gcc/clang and AVX2/NEON; the [Vectorized]-codegen follow-up of gh-ocannl-164). The loop must
     start at 0 and its body must be a sequence of plain [Set] statements over one floating
     precision, with every access that mentions the loop index contiguous in it (the index appears
     only in the last component, with coefficient 1 — the flat offset then advances by exactly 1 per
     iteration). Index-free subexpressions render as scalars (vector-scalar arithmetic splats across
     lanes); vector subexpressions allow [Add]/[Sub]/[Mul]/[Div]/[Neg] and fused [FMA] (matching the
     scalar path's [fmaf]/[fma] rounding; see the note in [vec_expr]). At most one store per node,
     and every read of a stored node must use the store's exact index vector — vector semantics
     evaluates all lanes' loads before the store, so cross-lane flow would reorder against the
     serial loop. The main loop advances by [lanes]; a serial remainder loop reuses [body_doc].
     Anything else falls back to [vectorize_pragma] / serial. *)
  let try_vectorize ctx ~render ({ i; from_; to_; body; _ } as loop) () : rendered_loop option =
    let open PPrint in
    with_speculative_reads ctx (fun () ->
        try
          if simd_declined ~from_ then raise Vectorization_declined;
          let extent = to_ + 1 in
          let stmts = Low_level.nonempty_stmts body in
          let sets =
            List.map stmts ~f:(function
              | Low_level.Set { tn; idcs; llsc; _ } -> (tn, idcs, llsc)
              | _ -> raise Vectorization_declined)
          in
          if List.is_empty sets then raise Vectorization_declined;
          (* The lane geometry is keyed off the *compute* precision (gh-ocannl-517): narrow storage
             pairs a half-width memory vector with a full-width f32 register, and the conversion
             rides the load and the store. *)
          let prec =
            let tn, _, _ = List.hd_exn sets in
            comp_prec (Lazy.force tn.Tn.storage_prec)
          in
          let lanes =
            match B.vector_style with
            | `Vec_extensions -> (
                if not (B.vector_prec_ok prec) then raise Vectorization_declined;
                match vec_lanes_for ~prec ~extent with
                | Some l -> l
                | None -> raise Vectorization_declined)
            | `Packed_struct ->
                let store_precs =
                  List.map sets ~f:(fun (tn, _, _) -> Lazy.force tn.Tn.storage_prec)
                in
                if not (packed_prec_ok ~store_precs prec) then raise Vectorization_declined;
                let lanes = packed_lanes prec in
                if extent < lanes then raise Vectorization_declined;
                lanes
          in
          let written = Hashtbl.create (module Int) in
          List.iter sets ~f:(fun (tn, idcs, llsc) ->
              let store_prec = Lazy.force tn.Tn.storage_prec in
              if not (Ops.equal_prec (comp_prec store_prec) prec) then raise Vectorization_declined;
              (* gh-ocannl-2412: an RNG conversion picks both its generator and its lane count from
                 the precision it renders at ([store_precs]), so splatting a loop-invariant RNG
                 subexpression at a widened compute precision [prec] would run the wrong generator
                 and read past its lanes. Decline to vectorize so the serial path renders at storage
                 precision, matching [try_vectorize_reduce]'s [Skip_accum_pinned] decline. *)
              if Low_level.mentions_rng_conversion llsc && not (Ops.equal_prec store_prec prec) then
                raise Vectorization_declined;
              match Hashtbl.add written ~key:tn.Tn.uid ~data:idcs with
              | `Ok -> ()
              | `Duplicate -> raise Vectorization_declined);
          let stmts_docs = ref [] in
          let emit d = stmts_docs := d :: !stmts_docs in
          let fresh =
            let ctr = ref 0 in
            fun pfx ->
              Int.incr ctr;
              Printf.sprintf "%s%d__" pfx !ctr
          in
          let prelude, recorded_sets =
            match B.vector_style with
            | `Vec_extensions ->
                emit_vec_extensions ctx ~scalar:render.scalar loop ~prec ~lanes ~written ~emit
                  ~fresh sets
            | `Packed_struct ->
                emit_packed_struct ctx ~scalar:render.scalar loop ~prec ~lanes ~written ~emit ~fresh
                  sets
          in
          let ivar = symbol_ident i in
          let body_vec = separate hardline (List.rev !stmts_docs) in
          note_vector_width ctx ~prec ~lanes;
          Some
            (render_loop ctx loop
               (Render_simd_elementwise { lanes })
               (fun () ->
                 List.iter recorded_sets ~f:(fun (tn, llsc, emitted_reads) ->
                     record_classified_store ctx ~tn ~reads:(reads_of_uids emitted_reads) llsc);
                 string
                   (Printf.sprintf "{ /* Vectorized rendering: %d lanes of %s. */" lanes
                      (B.typ_of_prec prec))
                 ^^ nest 2
                      (hardline ^^ prelude ^^ simd_counter_decl ivar ^^ hardline
                      ^^ string
                           (Printf.sprintf "for (; %s + %d <= %d; %s += %d) {" ivar lanes extent
                              ivar lanes)
                      ^^ nest 2 (hardline ^^ body_vec)
                      ^^ hardline ^^ string "}" ^^ hardline
                      ^^ simd_tail_loop ~ivar ~to_ ((body_doc ctx ~render loop) ()))
                 ^^ hardline ^^ string "}"))
        with Vectorization_declined -> None)

  (* SIMD reduction rendering of a [Vectorized] accumulation loop (gh-ocannl-468; ggml's
     [ggml_vec_dot_f32] pattern, ggml/src/ggml-cpu/vec.h). A recognized accumulation body [acc[idcs]
     = op(acc[idcs], contrib(i))] renders as a 1×[chains] grid of independent vector accumulator
     registers — splitting the loop-carried dependency into [chains * lanes] independent chains is
     exactly the strict-FP reassociation the [Vectorized] retype licenses — updated in a fused main
     loop advancing by [chains * lanes], then folded register-wise, lane-wise, and finally into the
     accumulator cell; a serial tail loop reuses the scalar body. [chains] defaults to 4 (ggml's
     [GGML_F32_ARR]: enough independent chains to cover the FMA latency-throughput gap), halved
     until the first-block initialization fits the extent. Initializing the chains from the first
     [chains] blocks of contributions avoids needing an identity constant, so [Max]/[Min] reductions
     work unchanged. [`Vec_extensions] only: on GPU backends reductions parallelize via
     [Workgroup_reduce] warp shuffles instead, and a bailed-out accumulation falls back to a plain
     serial loop (never to [vectorize_pragma], which would assert iteration independence). *)
  let try_vectorize_reduce ctx ~render ({ i; from_; to_; body; _ } as loop) () :
      rendered_loop option =
    let open PPrint in
    with_speculative_reads ctx (fun () ->
        try
          (match B.vector_style with
          | `Vec_extensions -> ()
          | `Packed_struct -> raise Vectorization_declined);
          if simd_declined ~from_ then raise Vectorization_declined;
          (* Two accumulator targets: a memory cell (the ordinary form), or the scope LOCAL of a
             widened reduction (gh-ocannl-639: the loop sits inside the accumulator's [Local_scope],
             its update is a [Set_local] — recognizing it here is what lets a vectorized inner
             reduction axis keep the whole nest's compute-precision residency, its chains folding
             into the local with no storage round-trip at all). *)
          let acc_target, op, contrib, decided =
            match statement_accumulation ((decide_accum_width ctx loop) ()) with
            | Some sa ->
                (* gh-ocannl-754: the chains hold the accumulator across the level, so the grid may
                   take the statement only where the shared decision lets the serial rendering
                   localize it — or where the residency is the storage width and the decline changes
                   nothing. A pinned body at a wider residency (an RNG-bearing contribution on a
                   widening backend) bails to the serial fallback, which keeps the per-step
                   narrowing the pin asks for. *)
                (match sa.sa_pinned with
                | None -> ()
                | Some Skip_accum_pinned ->
                    if not (residency_is_storage sa.sa_tn) then raise Vectorization_declined
                | Some (Skip_debug_logging | Skip_dead_level) -> raise Vectorization_declined);
                (`Cell (sa.sa_tn, sa.sa_idcs), sa.sa_op, sa.sa_contrib, Some sa)
            | None -> (
                match Low_level.nonempty_stmts body with
                | [ Low_level.Set_local (id, llsc) ] -> (
                    match Low_level.accum_local_update_parts ~id llsc with
                    | Some (op, contrib) -> (`Local id, op, contrib, None)
                    | None -> raise Vectorization_declined)
                | _ -> raise Vectorization_declined)
          in
          let prec =
            match acc_target with
            | `Cell (tn, _) ->
                let store_prec = Lazy.force tn.Tn.storage_prec in
                let p = comp_prec store_prec in
                (* The chains and the direct-cell fold hold the accumulator at [p], so the
                   direct-cell form honors the accumulator-width contract only where [p] IS the
                   residency. Under [Fp16_wide] with [narrow_compute_f32 = false] on a native-fp16
                   target, [acc_prec] resolves an f16 cell to f32 while [comp_prec] stays half —
                   half register chains would round narrowly while the serial schedule localizes at
                   f32 (Codex P1 round 2 on staging PR #477). Bail: the dispatch then reaches
                   [try_localize_serial_reduce], whose scope carries [acc_prec]. The [Vectorized]
                   level rides into the scope and this rendering is attempted again on the [`Local]
                   target at the residency, but [vec_expr]'s compute-width gates decline the
                   contribution there too (its operands' own compute width is half), so this policy
                   corner renders the localized SERIAL form — width-correct, SIMD forfeited;
                   [accum_width.ml]'s vec leg pins that outcome. *)
                if not (Ops.equal_prec (acc_prec store_prec) p) then raise Vectorization_declined;
                p
            | `Local id -> (scope_prec_of ctx) id
          in
          if not (B.vector_prec_ok prec) then raise Vectorization_declined;
          (* A loop-invariant contribution deserves strength reduction, not chains. *)
          if not ((scalar_mentions loop) contrib) then raise Vectorization_declined;
          let extent = to_ + 1 in
          (* Not [vec_lanes_for]: this rendering pays a horizontal fold as long as the lane count,
             so the width is ranked against the update-plus-epilogue cost — see
             {!Backend_intf.simd_reduce_lanes_for}. *)
          let lanes =
            match
              simd_reduce_lanes_for ~vector_bytes:B.vector_file.bytes
                ~elt_bytes:(Ops.prec_in_bytes prec) ~extent
            with
            | Some l -> l
            | None -> raise Vectorization_declined
          in
          let chains = simd_reduce_chains ~lanes ~extent in
          let step = chains * lanes in
          let vtyp, typedef_doc = vec_ext_typ ~prec ~lanes in
          let extra_typedefs = Hashtbl.create (module String) in
          let need_typedef name doc = Hashtbl.set extra_typedefs ~key:name ~data:doc in
          (* The accumulator is not vector-loaded ([contrib] cannot touch it, per the recognizer),
             so nothing is [written] from the vector expressions' viewpoint. *)
          let written = Hashtbl.create (module Int) in
          let stmts_docs = ref [] in
          let emit d = stmts_docs := d :: !stmts_docs in
          let take () =
            let docs = List.rev !stmts_docs in
            stmts_docs := [];
            docs
          in
          let fresh =
            let ctr = ref 0 in
            fun pfx ->
              Int.incr ctr;
              Printf.sprintf "%s%d__" pfx !ctr
          in
          let _vec_expr, vec_operand =
            (vec_ext_machinery ctx ~scalar:render.scalar loop)
              ~prec ~lanes ~vtyp ~written ~emit ~fresh ~need_typedef
          in
          (* Chain [c] consumes the flat-offset window shifted by [c * lanes]: under the contiguity
             rule the shift is a constant added to each access's last (loop-index) component. *)
          let shift_idx ~by (idx : Indexing.axis_index) =
            match idx with
            | Indexing.Iterator s when Indexing.equal_symbol s i ->
                Indexing.affine ~symbols:[ (1, s) ] ~offset:by
            | Indexing.Affine { symbols; offset }
              when List.exists symbols ~f:(fun (_, s) -> Indexing.equal_symbol s i) ->
                Indexing.affine ~symbols ~offset:(offset + by)
            | _ -> idx
          in
          let rec shift ~by (llsc : Low_level.scalar_t) : Low_level.scalar_t =
            if by = 0 then llsc
            else
              match llsc with
              | Low_level.Get (tn, idcs) -> Low_level.Get (tn, Array.map idcs ~f:(shift_idx ~by))
              | Round_read (Read_get (tn, idcs), t) ->
                  Round_read (Read_get (tn, Array.map idcs ~f:(shift_idx ~by)), t)
              | Binop (op, (a, pa), (b, pb)) -> Binop (op, (shift ~by a, pa), (shift ~by b, pb))
              | Ternop (op, (a, pa), (b, pb), (c, pc)) ->
                  Ternop (op, (shift ~by a, pa), (shift ~by b, pb), (shift ~by c, pc))
              | Unop (op, (a, pa)) -> Unop (op, (shift ~by a, pa))
              (* Any other index-mentioning form bails inside [vec_ext_machinery]. *)
              | _ -> llsc
          in
          let ivar = symbol_ident i in
          let grid = vec_acc_grid ~prefix:("vred_" ^ ivar) ~rows:1 ~cols:chains in
          let acc_regs = grid.(0) in
          let (init_docs, update_docs, folds, tail_body, store), emitted_reads =
            let render_body () =
              (* Chain initialization from the first [chains] blocks, read at [i = 0]. *)
              Array.iteri acc_regs ~f:(fun c name ->
                  let rhs = vec_operand (shift ~by:(c * lanes) contrib) prec in
                  emit (string (vtyp ^ " " ^ name ^ " = ") ^^ rhs ^^ semi));
              let init_docs = take () in
              (* The fused main-loop body: one independent update per chain. *)
              Array.iteri acc_regs ~f:(fun c name ->
                  match (op, contrib) with
                  | Ops.Add, Low_level.Binop (Ops.Mul, (a, pa), (b, pb)) ->
                      (* The dot-product case (also reached from the recognizer's FMA form):
                         fused-multiply-accumulate straight into the chain register. *)
                      let bind llsc p =
                        let nm = fresh "vfop" in
                        emit
                          (string (vtyp ^ " " ^ nm ^ " = ")
                          ^^ vec_operand (shift ~by:(c * lanes) llsc) p
                          ^^ semi);
                        nm
                      in
                      let na = bind a pa in
                      let nb = bind b pb in
                      emit (vec_acc_fma ~prec ~lanes ~dst:name ~a:na ~b:nb)
                  | _ ->
                      let nm = fresh "vsrc" in
                      emit
                        (string (vtyp ^ " " ^ nm ^ " = ")
                        ^^ vec_operand (shift ~by:(c * lanes) contrib) prec
                        ^^ semi);
                      emit (vec_acc_combine ~prec ~lanes ~op ~dst:name ~src:nm));
              let update_docs = take () in
              let total = "vred_total_" ^ ivar ^ "__" in
              (* The accumulator cell itself stays at its storage precision: the fold reads it
                 widened and narrows the combined value once, exactly as the scalar path's [Set]
                 does (gh-ocannl-517); a scope-local target is already at [prec] and takes the
                 combined value with no conversion. The scalar REMAINDER (a non-multiple extent's
                 tail) folds into the compute-precision [total] BEFORE that single store
                 (gh-ocannl-639): the original per-step body would narrow the vector partial mid-way
                 and then narrow again per tail step, splitting this rendering from the widened
                 serial baseline on exactly the non-dividing extents. *)
              let folds =
                vec_acc_grid_fold ~prec ~lanes ~op grid
                @ vec_acc_lane_fold ~prec ~lanes ~op ~vname:acc_regs.(0) ~out:total
              in
              let tail_roots, tail_defs, tail_update =
                match (op, contrib) with
                | Ops.Add, Low_level.Binop (Ops.Mul, (a, _), (b, _)) ->
                    (* Mirror the widened serial baseline's fused update ([pp_scalar]'s homogeneous
                       FMA), or the tail's mul-then-add would round differently from the serial
                       candidate's fmaf on the same steps. *)
                    let da, ea = render.scalar ctx prec a in
                    let db, eb = render.scalar ctx prec b in
                    ( [ (prec, a); (prec, b) ],
                      da @ db,
                      string total ^^ string " = "
                      ^^ B.ternop_syntax prec Ops.FMA ea eb (string total)
                      ^^ semi )
                | _ ->
                    let dc, ec = render.scalar ctx prec contrib in
                    ( [ (prec, contrib) ],
                      dc,
                      string total ^^ string " = "
                      ^^ B.binop_syntax prec op (string total) ec
                      ^^ semi )
              in
              let tail_body =
                pp_local_defs ctx ~check:(None, tail_roots) tail_defs ^^ tail_update
              in
              let store =
                match acc_target with
                | `Cell (tn, idcs) ->
                    let store_prec = Lazy.force tn.Tn.storage_prec in
                    let widen = B.convert_precision ~from:store_prec ~to_:prec in
                    let narrow = B.convert_precision ~from:prec ~to_:store_prec in
                    let cell () =
                      string (get_ident tn)
                      ^^ brackets (pp_array_offset (idcs, Lazy.force tn.Tn.dims))
                    in
                    cell () ^^ string " = "
                    ^^ wrap_conversion narrow
                         (B.binop_syntax prec op (wrap_conversion widen (cell ())) (string total))
                    ^^ semi
                | `Local id ->
                    let update =
                      pp_scope_id id ^^ string " = "
                      ^^ B.binop_syntax prec op (pp_scope_id id) (string total)
                      ^^ semi
                    in
                    update ^^ touched_epilogue ctx id
              in
              (init_docs, update_docs, folds, tail_body, store)
            in
            match acc_target with
            | `Cell _ -> capture_stmt_reads ctx render_body
            | `Local _ -> (render_body (), [])
          in
          (* Past every bail-out: the grid renders, and the census says which decision it took its
             width from. A scope-local target sits inside a scope that was censused when it was
             minted, so it records nothing here. *)
          Option.iter decided ~f:(fun sa -> (record_peel_site ctx loop) (width_site sa));
          note_vector_width ctx ~prec ~lanes;
          let target = match acc_target with `Cell _ -> `Cell | `Local _ -> `Local in
          Some
            (render_loop ctx loop
               (Render_simd_reduce { target; lanes; chains })
               (fun () ->
                 (match acc_target with
                 | `Cell (tn, _) ->
                     let reads =
                       if !(ctx.render_census_enabled) then
                         reads_of_uids (tn.Tn.uid :: emitted_reads)
                       else []
                     in
                     record_store_render ctx tn ~reads Store_simd_epilogue
                 | `Local _ -> ());
                 string
                   (Printf.sprintf
                      "{ /* Vectorized reduction rendering: %d chain(s) of %d lanes of %s. */"
                      chains lanes (B.typ_of_prec prec))
                 ^^ nest 2
                      (hardline
                      ^^ separate hardline (typedef_doc :: registered_typedefs extra_typedefs)
                      ^^ hardline ^^ simd_counter_decl ivar ^^ hardline
                      ^^ separate hardline init_docs ^^ hardline
                      ^^ string
                           (Printf.sprintf "for (%s = %d; %s + %d <= %d; %s += %d) {" ivar step ivar
                              step extent ivar step)
                      ^^ nest 2 (hardline ^^ separate hardline update_docs)
                      ^^ hardline ^^ string "}" ^^ hardline ^^ separate hardline folds ^^ hardline
                      ^^ simd_tail_loop ~ivar ~to_ tail_body
                      ^^ hardline ^^ store)
                 ^^ hardline ^^ string "}"))
        with Vectorization_declined -> None)

  (* The lane all-reduce (gh-ocannl-1124): a [Workgroup_reduce] loop whose body is ONE accumulation
     into the fused attention backward's [dp] scope local ({!Online_softmax.reassociable_local}),
     [for e { dp := dp op contrib(e) }] -- the default GPU schedule retypes that preamble reduction
     so, beside a lane loop of the same extent. The provenance, not the local target, is the marker:
     an explicitly staged reduction may bind a [Workgroup_reduce] loop over a thread-private local
     to leave each lane its own partial for a later staged tree, and it keeps the hardware binding
     it always had. A scope local is thread-private, so the loop's serial meaning is that EVERY
     thread ends holding [acc op (the whole reduction)]; this is the lane-uniform result contract,
     and both renderings below honour it:

     - the butterfly: each lane computes the contribution at its own index (the loop's symbol bound
     to the workgroup's [.x] register, the slot it shares with the output lanes -- no lane axis of
     its own), the [ocannl_shfl_xor] tree over [warp_shuffle_stages] leaves the total in every lane
     (an XOR butterfly is an all-reduce: after the last stage each lane holds the combination of
     every lane), and every lane folds it into its local. At one simdgroup ([extent = warp_size]):
     no shared memory and no barrier, so no scratch can be overwritten early and no inactive lane
     can miss a barrier. Across [k > 1] whole simdgroups (gh-ocannl-1168): lane 0 of each simdgroup
     stores its butterfly total into a [k]-slot workgroup-shared array, a barrier, every lane reads
     all [k] slots and combines them in slot order (the same order in every lane, so every lane
     holds the bitwise-same total, as the butterfly's lanes do), and a SECOND barrier before the
     local is updated, so the next execution of this reduction -- the next pair of the serial loop
     around it -- cannot overwrite a slot some lane has not read yet. Every lane of the workgroup
     reaches both barriers: the loop is the whole [.x] dimension (no launch guard), the workgroup
     has no other dimension, and no workgroup loop or lane-dependent [If] encloses it -- each
     condition reads only constants and index symbols no workgroup loop binds, never a scope local
     or memory, which could carry a lane-dependent value ([Low_level.lane_all_reduce_sites]; the
     lane geometry places it in the lane-uniform preamble, a sibling of the lane loop). A site
     failing that renders serially in every lane, whatever its width. Taken when the loop spans
     whole simdgroups, is the whole [.x] workgroup dimension (so every lane of each simdgroup
     reaches every shuffle), sits at slot 0 with a bound register, and the local resides at f32/f64
     (the precisions [ocannl_shfl_xor] is overloaded at); past one simdgroup also when the backend
     has barriers and workgroup-shared declarations and the workgroup is one-dimensional ([.x]
     alone: the slots are indexed by simdgroup along [.x]). Reassociation is the [Workgroup_reduce]
     annotation's license.

     - otherwise the plain serial loop, in every lane: a partial simdgroup (the shuffle would read
     lanes outside the reduction), a backend without shuffles (cc), a workgroup with a second
     dimension, a site under lane-dependent control, a narrow residency, or a logged run. Binding
     the index like a [Workgroup] axis instead would leave each lane its own term only -- wrong for
     this local, every reader of which wants the whole sum -- which is why this arm owns it and
     never falls through to the binding.

     [None] for any other body or local: those keep [try_warp_reduce]'s cell-target rendering and
     its fallbacks, the hardware binding among them. *)
  let try_lane_all_reduce ctx ~render ({ i; from_; to_; body; _ } as loop) () : rendered_loop option
      =
    let open PPrint in
    let extent = to_ - from_ + 1 in
    let stmts = Low_level.strip_launch_guard ~index:i ~extent body in
    match stmts with
    | [ Low_level.Set_local (id, llsc) ] when Online_softmax.reassociable_local id.Low_level.tn -> (
        match Low_level.accum_local_update_parts ~id llsc with
        | None -> None
        | Some (op, contrib) ->
            let prec = (scope_prec_of ctx) id in
            let axis = find_hardware_axis ctx i in
            let slot_max = workgroup_x_extent ctx.current_hardware_axes in
            let register =
              match axis with Some a when a.Low_level.ha_slot = 0 -> bound_register a | _ -> None
            in
            let shuffle =
              match (register, prec) with
              | Some reg, (Ops.Single_prec _ | Ops.Double_prec _)
                when B.warp_size > 1 && from_ = 0
                     && extent % B.warp_size = 0
                     && extent = slot_max
                     && not (Utils.debug_log_from_routines ()) ->
                  let num_warps = extent / B.warp_size in
                  (* Past one simdgroup: the backend half and the structural half of the one
                     predicate the schedule's memory estimate reads too
                     ([Low_level.inserted_collectives] derives [Lane_all_reduce_partials] from
                     [lane_all_reduce_sites]' [lar_cross_simdgroup] for multi-warp extents). *)
                  let cross_simdgroup () =
                    (codegen_capabilities (module B)).lane_all_reduce_workgroup_bytes ~extent ~prec
                    = num_warps * Ops.prec_in_bytes prec
                    && List.exists (Lazy.force ctx.inserted_collectives) ~f:(fun ic ->
                        Indexing.equal_symbol ic.Low_level.ic_index i
                        && Low_level.equal_inserted_collective_form ic.Low_level.ic_form
                             Low_level.Lane_all_reduce_partials
                        && ic.Low_level.ic_uniform)
                  in
                  (* Within one simdgroup: every lane of the warp must reach the shuffles
                     (gh-ocannl-1334), the question [Low_level.inserted_collectives] answers by
                     listing the butterfly only where it holds -- the listing the validator
                     reads. *)
                  let butterfly () =
                    List.exists (Lazy.force ctx.inserted_collectives) ~f:(fun ic ->
                        Indexing.equal_symbol ic.Low_level.ic_index i
                        && Low_level.equal_inserted_collective_form ic.Low_level.ic_form
                             Low_level.Lane_all_reduce_butterfly
                        && ic.Low_level.ic_uniform)
                  in
                  if (num_warps = 1 && butterfly ()) || (num_warps > 1 && cross_simdgroup ()) then
                    Some (reg, num_warps)
                  else None
              | _ -> None
            in
            Some
              (match shuffle with
              | None -> (serial_loop ctx ~render loop) ()
              | Some (reg, num_warps) ->
                  render_loop ctx loop
                    (Render_lane_all_reduce { warps = num_warps })
                    (fun () ->
                      let ident = symbol_ident i in
                      let ctyp = B.typ_of_prec prec in
                      let vname = derived_name (fst lane_reduce_derivations) ident in
                      let combine a b = B.binop_syntax prec op a b in
                      let local_defs, contrib_doc = render.scalar ctx prec contrib in
                      let local_defs =
                        pp_local_defs ctx ~check:(None, [ (prec, contrib) ]) local_defs
                      in
                      (* Past one simdgroup: the partials through workgroup-shared memory, between
                         the two barriers every lane reaches (see the comment above). *)
                      let across_simdgroups =
                        if num_warps = 1 then empty
                        else
                          let pname = derived_name (snd lane_reduce_derivations) ident in
                          stage_warp_partials ~ident ~ctyp ~vname ~pname ~num_warps
                          ^^ string (Printf.sprintf "%s = %s[0];" vname pname)
                          ^^ concat
                               (List.map (List.range 1 num_warps) ~f:(fun w ->
                                    hardline
                                    ^^ string (vname ^ " = ")
                                    ^^ combine (string vname)
                                         (string (Printf.sprintf "%s[%d]" pname w))
                                    ^^ semi))
                          ^^ hardline ^^ workgroup_barrier () ^^ hardline
                      in
                      warp_shuffle_block
                        ~header:
                          (Printf.sprintf
                             "{ /* Workgroup_reduce lane all-reduce into a scope local: extent %d \
                              = %s; the total lands in every lane. */"
                             extent
                             (if num_warps = 1 then "one simdgroup"
                              else Printf.sprintf "%d simdgroups of %d" num_warps B.warp_size))
                        ~i ~reg ~ctyp ~vname ~combine ~local_defs ~contrib_doc
                        (across_simdgroups ^^ pp_scope_id id ^^ string " = "
                        ^^ combine (pp_scope_id id) (string vname)
                        ^^ semi ^^ touched_epilogue ctx id))))
    | _ -> None

  (* Warp-shuffle rendering of a [Workgroup_reduce] accumulation loop (gh-ocannl-462; llm.c's
     [warpReduceSum] / [blockReduce] idiom, llmc/cuda_utils.cuh). Recognizes a body that is a single
     accumulation statement [acc[idcs] = op(acc[idcs], contrib)] (or its FMA form [acc = FMA(a, b,
     acc)]) where [idcs] does not mention the loop index and [op] is an associative-commutative
     reduction — such a body IS the loop's serial meaning, so backends without shuffle support
     ([warp_size = 0]) render it with the ordinary fallbacks. With shuffle support the loop renders
     as: every thread computes its contribution, a log2(warp) [ocannl_shfl_xor] tree reduces within
     each warp, then (for multi-warp extents) lane 0 of each warp stages one value in a
     workgroup-shared slot, a barrier, and the first warp shuffle-reduces the per-warp partials —
     thread 0 finally folds the total into the accumulator (reassociation is the annotation's
     license, like [Vectorized]). This halves the shared-memory traffic and barrier count of the
     explicitly staged tree, which remains supported: unrecognized bodies keep the [Workgroup]-style
     hardware binding and their own staging and barriers.

     The multi-warp phase needs no identity constant: [num_warps] must be a power of two, and XOR
     with offsets [< num_warps] maps lanes [< num_warps] onto themselves, so the garbage held by
     lanes [>= num_warps] never mixes into the reduced prefix.

     A recognized accumulation that cannot be rendered (extent not covering whole warps, reduce axis
     not at workgroup slot 0, ...) raises: binding the index like a plain [Workgroup] axis would
     make every thread race the read-modify-write. *)
  let try_warp_reduce ctx ~render ({ i; from_; to_; body; _ } as loop) () : rendered_loop option =
    let open PPrint in
    if B.warp_size <= 0 then None
    else
      let extent = to_ - from_ + 1 in
      (* When this loop's extent is smaller than its slot's launch dimension,
         [guard_annotated_extents] has already wrapped the body in the synthetic launch guard [If (i
         < extent)]. Strip exactly that shape via {!Low_level.strip_launch_guard} — it is vacuous
         with respect to the loop's own iteration space — so a guarded accumulation is still
         recognized, and then rejected by the extent-coverage check below, instead of silently
         racing under the hardware-binding fallback (PR #119 review). *)
      let stmts = Low_level.strip_launch_guard ~index:i ~extent body in
      let failure_detail msg =
        "C_syntax.pp_ll: Workgroup_reduce loop " ^ symbol_ident i
        ^ " is a recognized accumulation, but the warp-shuffle rendering requires " ^ msg
        ^ " (a plain hardware binding would race the accumulator update)"
      in
      let fail msg = invalid_arg (failure_detail msg) in
      let decision = (decide_accum_width ctx loop) ~body:(Low_level.unflat_lines stmts) () in
      match statement_accumulation decision with
      | None -> (
          match decision with
          | Accum_base { verdict = { guards = []; _ }; _ } ->
              (* The shared decision found an accumulation into a cell every lane shares — a nest of
                 levels below this one, or a schedule-minted scope — with no guard selecting among
                 the lanes. The shuffle cannot render it, and binding the index would have every
                 lane read-modify-write the one cell; before gh-ocannl-754 this fell through to that
                 binding silently. *)
              raise
                (Schedule_outcome.Cause_at
                   ( Backend_codegen,
                     Illegal_schedule
                       {
                         check = "warp_shuffle_nested_accumulation";
                         detail =
                           failure_detail
                             "a single accumulation statement as its body: the accumulation found \
                              under this level (a nest of inner levels, or a schedule-minted \
                              scope) is one the shuffle cannot render, and it is unguarded, so \
                              every lane would update the same cell";
                       } ))
          | Accum_base _ | Accum_not_a_nest _ ->
              (* Not an accumulation the shuffle owns. The hardware binding is the correct rendering
                 of an explicitly staged tree (per-lane cells, lane-pinned final store) and of a
                 per-lane update — and a silent race for a body that stores to a cell the lanes
                 share: a level with a sibling statement, a data-dependent guard, or an inner nest,
                 which the peel refuses as [Accum_not_a_nest] and which fell through to the binding
                 until gh-ocannl-950. The binding is what makes the lane a thread, so the binding's
                 legality question is asked here, of this lane alone (the kernel's other bound axes
                 were judged before rendering): does every store under the level separate it
                 ([Low_level.unseparated_thread_write], gh-ocannl-959)? *)
              (match find_hardware_axis ctx i with
              | Some a when Option.is_some (bound_register a) ->
                  (refuse_unseparated_thread_write ctx)
                    ~site:
                      ("C_syntax.pp_ll: Workgroup_reduce loop " ^ symbol_ident i
                     ^ " binds the lane index (its body is not a single accumulation the warp \
                        shuffle can render: a sibling statement, a guard, or an inner nest), and \
                        under that binding the kernel")
                    ~deferred:
                      (List.filter ctx.current_deferred_lanes ~f:(Fn.non (Indexing.equal_symbol i)))
              | _ -> ());
              None)
      | Some ({ sa_tn = tn; sa_idcs = idcs; sa_op = op; sa_contrib = contrib; _ } as sa) ->
          let warp = B.warp_size in
          assert (warp > 1 && Int.is_pow2 warp);
          (* gh-ocannl-682: the shuffle stages the accumulator at the backend's accumulator
             RESIDENCY ([acc_prec], gh-ocannl-663), not at the node's storage precision — the same
             residency every serial-rendered form of a recognized accumulation holds
             (gh-ocannl-639), so a [Workgroup_reduce] retype does not change the width a reduction
             accumulates at. [vname], the per-warp staging slots and the shuffle stages all live at
             [prec]; the narrow cell is read widened and written narrowed once, in [fold_total]. The
             gate is on the RESIDENCY, not on storage: where a backend's accumulators stay narrow
             (f16 under the default policy everywhere, and bf16 on HIP and Metal under [Bf16_narrow]
             — their defaults resolve wide since gh-ocannl-1051 and gh-ocannl-2029) there is no
             wider value to shuffle and no [ocannl_shfl_xor] overload to shuffle it with, so those
             keep the loud refusal rather than gaining an untested narrow-shuffle path. *)
          let store_prec = Lazy.force tn.Tn.storage_prec in
          let prec = acc_prec store_prec in
          (match prec with
          | Ops.Single_prec _ | Ops.Double_prec _ -> ()
          | _ ->
              fail
                (Printf.sprintf
                   "a single- or double-precision accumulator residency (accum_prec resolves %s \
                    storage to %s)"
                   (Ops.prec_string store_prec) (Ops.prec_string prec)));
          (* gh-ocannl-754: the shuffle may widen only where the serial rendering widens, and the
             shared decision is what says so. gh-ocannl-682's storage pin — an RNG-bearing update
             keeps a storage-width accumulator in every rendering of its level — is one of the
             shared decision's declines ([Low_level.decide_accum_width]'s [Skip_accum_pinned],
             gh-ocannl-1151). An RNG conversion picks both its result type and which random bits it
             consumes from the precision it renders at (gh-ocannl-517), so the serial rendering
             accumulates such an update directly in the narrow cell, narrowing on EVERY iteration; a
             rendering that instead accumulated the whole reduction at [accum_prec] and narrowed
             once would change the accumulator's WIDTH, not merely the association. So a
             storage-pinned statement is refused only where the residency is actually wider: at
             f32/f64 storage, and on every backend that does not widen, the two coincide, and such a
             reduction shuffles exactly as it did before gh-ocannl-682. *)
          (match sa.sa_pinned with
          | None -> ()
          | Some Skip_debug_logging -> fail "debug_log_from_routines to be disabled"
          | Some Skip_dead_level -> fail "a live extent (the level is dead: to_ < from_)"
          | Some Skip_accum_pinned ->
              if not (residency_is_storage tn) then
                fail
                  (Printf.sprintf
                     "a contribution free of RNG conversions when the accumulator residency (%s) \
                      is wider than storage (%s): the serial rendering of an RNG-bearing \
                      accumulation declines localization and narrows its accumulator every \
                      iteration, so shuffling this one at the residency would change the \
                      accumulation width rather than only its association"
                     (Ops.prec_string prec) (Ops.prec_string store_prec)));
          if extent % warp <> 0 then
            fail
              (Printf.sprintf "the extent (%d) to be a multiple of the warp size (%d)" extent warp);
          let num_warps = extent / warp in
          let axes = ctx.current_hardware_axes in
          if (hardware_axis_exn ctx i).Low_level.ha_slot <> 0 then
            fail "the reduce axis at workgroup slot 0 (warp lanes are consecutive .x threads)";
          if extent <> workgroup_x_extent axes then
            fail
              "the extent to cover the whole workgroup .x dimension (a smaller sibling extent \
               would diverge the shuffles)";
          let reg =
            match B.hardware_index ~kind:`Workgroup ~slot:0 with
            | Some reg -> reg
            | None -> fail "the backend to bind workgroup slot 0"
          in
          if num_warps > 1 then (
            if not (Int.is_pow2 num_warps) then
              fail "a power-of-two number of warps (for the identity-free second phase)";
            if num_warps > warp then fail "at most warp-size warps (one second-phase slot per warp)";
            if serial_workgroup_lowering then fail "barrier and workgroup-shared support";
            if
              List.exists axes ~f:(fun a ->
                  match a.Low_level.ha_kind with
                  | `Workgroup -> not (Indexing.equal_symbol a.Low_level.ha_index i)
                  | `Grid -> false)
            then
              fail
                "the reduce axis to be the only workgroup axis (the per-warp staging slots are not \
                 replicated per sibling workgroup thread)");
          (* gh-ocannl-1238 / gh-ocannl-1334: every lane the collectives below span must reach them
             -- past one warp every lane of the workgroup the two barriers, within one every lane of
             the warp the shuffles. The notion of which statements insert a lane collective, and
             whether control uniform across its lanes reaches them, is
             [Low_level.inserted_collectives]' -- the one [validate_parallel] refused a divergent
             entry by before rendering began. Asked again here, so this rendering emits a collective
             only where that notion lists it: a site it does not list means the two recognizers
             drifted apart, and the validator never saw this collective. *)
          (let form, what =
             if num_warps > 1 then (Low_level.Warp_reduce_partials, "multi-warp")
             else (Low_level.Warp_reduce_shuffle, "single-warp")
           in
           match
             List.filter (Lazy.force ctx.inserted_collectives) ~f:(fun ic ->
                 Indexing.equal_symbol ic.Low_level.ic_index i
                 && Low_level.equal_inserted_collective_form ic.Low_level.ic_form form)
           with
           | [] ->
               invalid_arg
                 ("C_syntax.pp_ll: Workgroup_reduce loop " ^ symbol_ident i ^ " renders the " ^ what
                ^ " warp-shuffle reduction, but Low_level.inserted_collectives does not list it: \
                   the validator's notion of which statements insert a lane collective has drifted \
                   from this renderer's")
           | sites ->
               if List.exists sites ~f:(fun ic -> not ic.Low_level.ic_uniform) then
                 fail
                   (if num_warps > 1 then
                      "workgroup-uniform enclosing control (no enclosing workgroup loop, and no \
                       enclosing guard reading a scope local, memory, or a workgroup symbol): \
                       lanes on the other side of the guard would skip the cross-warp barrier"
                    else
                      "warp-uniform enclosing control (no enclosing guard reading a scope local, \
                       memory, or a slot-0 workgroup symbol): lanes on the other side of the guard \
                       would leave the rest shuffling with inactive lanes"));
          let ident = symbol_ident i in
          let ctyp = B.typ_of_prec prec in
          let vname = derived_name (fst warp_reduce_derivations) ident in
          let combine a b = B.binop_syntax prec op a b in
          let acc_doc =
            string (get_ident tn) ^^ brackets (pp_array_offset (idcs, Lazy.force tn.Tn.dims))
          in
          (* The cell keeps its storage precision (a declaration or a buffer element type is never
             [acc_prec]'d), so the one place the residency meets storage is this fold: read widened,
             combined at [prec], narrowed once. Empty spellings where the two coincide, which is
             every backend at f32/f64 storage. *)
          let widen = B.convert_precision ~from:store_prec ~to_:prec in
          let narrow = B.convert_precision ~from:prec ~to_:store_prec in
          let fold_total =
            let previous = wrap_conversion widen (load_cell ctx tn acc_doc) in
            let updated = wrap_conversion narrow (combine previous (string vname)) in
            group
              (string "if (" ^^ pp_symbol i ^^ string " == 0) "
              ^^ brace_block (acc_doc ^^ string " = " ^^ store_cell ctx tn updated ^^ semi))
          in
          let tail =
            if num_warps = 1 then fold_total
            else
              let pname = derived_name (snd warp_reduce_derivations) ident in
              (* gh-ocannl-1452: the schedule's workgroup-memory estimate charges this declaration
                 through the capability; a disagreement means the two have drifted apart. *)
              (let charged =
                 (codegen_capabilities (module B)).warp_reduce_workgroup_bytes ~extent ~prec
               in
               if charged <> num_warps * Ops.prec_in_bytes prec then
                 invalid_arg
                   (Printf.sprintf
                      "C_syntax.pp_ll: Workgroup_reduce loop %s declares %d %s partials, but the \
                       warp_reduce_workgroup_bytes capability the workgroup-memory estimate \
                       charges says %d bytes"
                      ident num_warps (Ops.prec_string prec) charged));
              stage_warp_partials ~ident ~ctyp ~vname ~pname ~num_warps
              ^^ group
                   (string (Printf.sprintf "if (%s < %d) " ident warp)
                   ^^ brace_block
                        (string
                           (Printf.sprintf "if (%s < %d) { %s = %s[%s]; }" ident num_warps vname
                              pname ident)
                        ^^ hardline
                        ^^ shuffle_stages ~combine ~vname ~width:num_warps
                        ^^ hardline ^^ fold_total))
              ^^ hardline ^^ workgroup_barrier ()
          in
          (* Past every refusal: the tree renders, and the census says which decision it took its
             width from. *)
          (record_peel_site ctx loop) (width_site sa);
          Some
            (render_loop ctx loop
               (Render_warp_shuffle { warps = num_warps })
               (fun () ->
                 (* The contribution renders at the residency, deliberately: operand widenings are
                    exact, so a narrow-times-narrow product is exact at [prec] — the same
                    full-precision-product-into-f32 semantics the serial legs and the tensor cores
                    apply (gh-ocannl-663's note in [Cuda_backend.accum_prec]). *)
                 let (local_defs, contrib_doc), emitted_reads =
                   capture_stmt_reads ctx (fun () ->
                       let local_defs, contrib_doc = render.scalar ctx prec contrib in
                       let local_defs =
                         pp_local_defs ctx ~check:(None, [ (prec, contrib) ]) local_defs
                       in
                       (local_defs, contrib_doc))
                 in
                 let reads =
                   if !(ctx.render_census_enabled) then reads_of_uids (tn.Tn.uid :: emitted_reads)
                   else []
                 in
                 record_store_render ctx tn ~reads Store_warp_epilogue;
                 warp_shuffle_block
                   ~header:
                     (Printf.sprintf
                        "{ /* Workgroup_reduce warp-shuffle rendering: extent %d = %d simdgroup(s) \
                         of %d. */"
                        extent num_warps warp)
                   ~i ~reg ~ctyp ~vname ~combine ~local_defs ~contrib_doc tail))

  (* gh-ocannl-639 / gh-ocannl-693: the plain-serial fallback of a reduction nest holds its
     accumulator in a scope LOCAL across the whole nest and stores once, after the nest — the same
     residency as [try_vectorize_reduce]'s epilogue, [try_register_tile]'s C-tile and virtual scopes
     ([scope_prec_of]). Two properties fall out of the one rewrite, and they are independent:

     - {b Width} (gh-ocannl-639): the local resides at the backend's accumulator precision
     ([acc_prec], gh-ocannl-663 — on CPU that is the compute precision) and narrows once at the
     store, so a reduction's effective accumulation width is set by the numerics policy, never by
     which schedule happened to place the accumulator in a register. - {b Residency}
     (gh-ocannl-693): the accumulator leaves the node's storage, so the nest performs one load and
     one store instead of a global read-modify-write per step. This holds at EVERY precision, the
     identity ones included — f32/f64/integers, [narrow_compute_f32 = false], native fp16, and the
     GPU backends' 16-bit precisions whose tensor units accumulate at storage width. At those the
     widening half is vacuous (the local's precision IS the storage precision) and the rewrite is
     exactly value-neutral, which is why it is unconditional: leaving it precision-gated made
     residency "whichever schedule happened to place it" at f32, and on Metal
     [volatile_serial_accumulation] pinned the resulting RMW to device memory by construction.

     Implemented as a local rewrite into exactly the [Local_scope] form virtualization gives virtual
     accumulators, rendered recursively: [scope_prec_of] (the minted scope is registered in
     [accum_scope_ids]) and the [Set_local]/[Get_local]/[Local_scope] arms already carry the
     residency, the widening and the single narrowing, so nothing new is emitted. Codegen is the
     ONLY place a materialized accumulator is localized ([optimize] rejects a [Local_scope] over a
     materialized node, gh-ocannl-681).

     The nest is peeled through Serial/[Unrolled]/[Vectorized] single-statement loop levels by
     [Low_level.peel_accum_nest], outermost-first ([pp_ll] recurses top-down), so the store lands
     above every enclosing level whose symbols the accumulator's cell is free of. A guard ([If])
     that is not pure-index, a sibling statement, or any other inner loop stops the peel at that
     level (the recognizer then fails or the localization shrinks to that sub-nest). Two more
     declines, both unchanged by gh-ocannl-693: under [debug_log_from_routines] the per-step [Set]
     form is kept. Since gh-ocannl-2111 a [Local_scope] in a [Set]'s value logs its body like any
     other kept scope, so the rewrite would no longer silence the per-iteration trace; what it would
     change is what the trace says. Per step, the [Set] form logs the source assignment's [debug]
     text and the node's cell at its offset, old value read from memory ([tn[off]{=old} = new]); the
     localized form logs the rendered C expression against a codegen-minted scope local, and names
     the node's cell once, at the closing store. Logging is the tool for reading what the program
     wrote where, so the trace stays node-addressed. The decision is
     [Low_level.decide_accum_width]'s, shared with [Schedule.Privatize] and the SIMD renderings,
     which bail under logging regardless (no per-lane trace), and the unroll mint declines with it,
     so logged unrolled and serial candidates both stay per-step; logged narrow runs already differ
     numerically from plain runs (every tensorized rendering declines under logging). And an update
     mentioning an RNG conversion is never localized: the conversion picks its result type AND which
     random bits it consumes from the precision it renders at (gh-ocannl-517's carve-out,
     [store_precs]), so rendering it inside a scope's precision would change the draw, not just move
     it.

     Interaction with [volatile_serial_accumulation] (Metal) has two forms. Localization lifts the
     node [Set] out of exactly the invariant-address loops, so the device-memory RMW predicate is
     false at a fully localized site. But gh-ocannl-731 showed the same shader compiler pass
     corrupting the replacement scope-local accumulation when its contribution reads through a
     pooled pointer; [Set_local] therefore renders those device reads through confined volatile
     pointer casts. Where the peel is blocked at an outer level, the device-memory RMW remains and
     its reads receive the same expression-level cast. *)
  let try_localize_serial_reduce ctx ~render ({ i; from_; to_; axis; in_loop; _ } as loop) () :
      rendered_loop option =
    (* The decision is the shared one above (gh-ocannl-754); this arm only renders what it says and
       records it. *)
    match (decide_accum_width ctx loop) () with
    | Accum_not_a_nest refusal ->
        (record_peel_site ctx loop) (Peel_refused refusal);
        None
    | Accum_base { pinned = Some skip; _ } ->
        (* The peel reached a base and the decision declined it — under logging, at a dead level, or
           the storage-pinned accumulator. A census that recorded the peel's success here would
           credit the site with a rewrite the kernel does not contain. *)
        (record_peel_site ctx loop) (Peel_not_attempted skip);
        None
    | Accum_base { tn; idcs; base; debug; rebuild; verdict; pinned = None } ->
        let rendered =
          render_loop ctx loop Render_localized_peel (fun () ->
              let id, update_code =
                match base with
                | `Update llsc ->
                    let id = Low_level.get_scope tn in
                    (* Codegen-minted, so the census over [B.procs] never saw it: register the scope
                       as an accumulator or [scope_prec_of] would resolve it at [comp_prec] and
                       defeat the widening on the backends where the two differ (gh-ocannl-663).
                       Fresh ids per mint, so no collision with a censused verdict. *)
                    Hash_set.add ctx.accum_scope_ids id.Low_level.scope_id;
                    (id, Low_level.Set_local (id, Low_level.subst_accum_read ~tn ~idcs ~id llsc))
                | `Scope (id, rest) ->
                    (* The scope-form base [Schedule.Unroll ~materialize:true] minted (or a previous
                       level of this very rewrite): hoist it through the enclosing reduction levels
                       by moving its init above them and keeping its updates inside — otherwise a
                       partially materialized nest would store and narrow the accumulator once per
                       remaining outer iteration. The scope id is reused, so the rng census's
                       storage-precision marking still applies; at storage precision the hoist is
                       value-neutral. *)
                    (id, Low_level.unflat_lines rest)
              in
              (* The level being rendered is re-wrapped around the rebuilt nest here; the peel never
                 saw its bounds, which is why the dead-level decline is the decision's and not the
                 peel's. *)
              let rebuild_hook b = Low_level.For_loop { index = i; from_; to_; body = b; axis } in
              let localized_symbols =
                i
                :: List.map (Low_level.write_demand (rebuild Low_level.Noop)).binders ~f:(fun b ->
                    b.Low_level.Access_fold.index)
              in
              let scope_body =
                let opening =
                  match !(ctx.current_localized_zero_seed) with
                  | Some seed
                    when Tn.equal seed.lzs_tn tn
                         && Array.equal Indexing.equal_axis_index seed.lzs_idcs idcs ->
                      if
                        List.for_all seed.lzs_repeated ~f:(fun repeated ->
                            List.mem localized_symbols repeated ~equal:Indexing.equal_symbol)
                      then begin
                        seed.lzs_consumed <- true;
                        Low_level.Constant 0.0
                      end
                      else Low_level.Get (tn, idcs)
                  | _ -> Low_level.Get (tn, idcs)
                in
                Low_level.Seq (Low_level.Set_local (id, opening), rebuild_hook (rebuild update_code))
              in
              let already_peeled = Hash_set.mem ctx.peeled_scope_ids id.Low_level.scope_id in
              Hash_set.add ctx.peeled_scope_ids id.Low_level.scope_id;
              (without_census ctx) (fun () ->
                  Int.incr ctx.peel_scope_depth;
                  Exn.protect
                    ~f:(fun () ->
                      render.stmt ctx ~in_loop
                        (Low_level.Set
                           {
                             tn;
                             idcs;
                             llsc =
                               Local_scope
                                 {
                                   id;
                                   body = scope_body;
                                   orig_indices = idcs;
                                   mint = Schedule_minted;
                                 };
                             debug;
                           }))
                    ~finally:(fun () ->
                      Int.decr ctx.peel_scope_depth;
                      if not already_peeled then
                        Hash_set.remove ctx.peeled_scope_ids id.Low_level.scope_id)))
        in
        (record_peel_site ctx loop) (Peel_localized verdict);
        Some rendered

  let localize_or_serial ctx ~render loop () : rendered_loop =
    match (try_localize_serial_reduce ctx ~render loop) () with
    | Some rendered -> rendered
    | None -> (serial_loop ctx ~render loop) ()

  let pp_seq ctx ~stmt ~in_loop ~stmt_ir c1 c2 : PPrint.document =
    let open PPrint in
    (* Note (gh-ocannl-639): a MATERIALIZED unroll of a reduction never reaches this arm as a run of
       adjacent same-cell [Set]s — [Schedule.Unroll ~materialize:true] rewrites a recognized
       accumulation nest into the scope-local form at unroll time, where the provenance lives. A
       codegen-side run collapse here was tried and rejected: it could not tell unrolled copies of
       one source assignment from two user-authored adjacent accumulations, whose separate stores
       (and separate narrowings) are their semantics. *)
    match (try_mma_fragment_scope ctx) ~render:(fun body -> stmt ctx ~in_loop body) stmt_ir with
    | Some doc -> doc
    | None ->
        let render_in_order left right =
          (* Rendering mutates occurrence-level state such as [zero_out_seen]; tuple component
             evaluation order is unspecified, so spell the program order explicitly. *)
          let left_doc = stmt ctx ~in_loop left in
          let right_doc = stmt ctx ~in_loop right in
          (left_doc, right_doc)
        in
        let d1, d2 =
          match Low_level.zero_initializer_target c1 with
          | Some tn -> (
              let next, rest = take_first_statement c2 in
              match localized_zero_seed_candidate tn next with
              | None -> render_in_order c1 c2
              | Some seed ->
                  let saved = !(ctx.current_localized_zero_seed) in
                  ctx.current_localized_zero_seed := Some seed;
                  let next_doc, next_loops, next_stores, next_reads =
                    capture_render_census ctx (fun () ->
                        Exn.protect
                          ~f:(fun () -> stmt ctx ~in_loop next)
                          ~finally:(fun () -> ctx.current_localized_zero_seed := saved))
                  in
                  let zero_doc =
                    if seed.lzs_consumed then begin
                      (* Preserve the occurrence-level first-touch fact: a later [Zero_out] is a
                         genuine re-zero even though this one emitted no statement. *)
                      Hash_set.add ctx.zero_out_seen tn.Tn.uid;
                      empty
                    end
                    else stmt ctx ~in_loop c1
                  in
                  (* Append [next]'s buffered census events AFTER [c1]'s so that when [c1] is not
                     consumed, the census reflects actual emission order ([c1] before [next]). *)
                  ctx.render_loop_census := next_loops @ !(ctx.render_loop_census);
                  ctx.render_store_census := next_stores @ !(ctx.render_store_census);
                  (match !(ctx.render_stmt_reads) with
                  | Some acc -> acc := next_reads @ !acc
                  | None -> ());
                  let rest_doc = Option.value_map rest ~default:empty ~f:(stmt ctx ~in_loop) in
                  let tail =
                    if PPrint.is_empty next_doc then rest_doc
                    else if PPrint.is_empty rest_doc then next_doc
                    else next_doc ^^ hardline ^^ rest_doc
                  in
                  (zero_doc, tail))
          | None -> render_in_order c1 c2
        in
        (* Avoid extra hardlines if one side is empty *)
        if PPrint.is_empty d1 then d2 else if PPrint.is_empty d2 then d1 else d1 ^^ hardline ^^ d2

  let pp_for_loop ctx ~render ~in_loop ~index:i ~from_ ~to_ ~body ~axis : PPrint.document =
    let open PPrint in
    (* Rendering phase of docs/design/axis-types-for-loops.md (§5): [Serial] loops render as C [for]
       statements; [Grid]/[Workgroup]/[Workgroup_reduce] loops bind their index to the backend's
       hardware register (at the signed [loop_index_type] width, with an explicit cast from the
       unsigned register) when [B.hardware_index] provides one, and fall back to a serial loop
       otherwise (legal absent barriers); [Vectorized] loops render serially, prefixed with
       [B.vectorize_pragma] when non-empty; [Unrolled] loops emit the repeated body with the index
       bound as a per-block constant. *)
    let loop =
      {
        i;
        from_;
        to_;
        body;
        axis;
        in_loop;
        censusing = !(ctx.peel_census_enabled) && Low_level.has_accumulating_cell body;
      }
    in
    let (Rendered_loop doc) =
      match axis with
      | Low_level.Serial -> (localize_or_serial ctx ~render loop) ()
      | Grid when Set.mem ctx.current_parallel_grid i -> (parallel_grid_loop ctx ~render loop) ()
      | Grid -> (hardware_binding ctx ~render loop) `Grid
      | Workgroup ->
          (hardware_binding ctx ~render loop)
            ~fallback:(localize_or_serial ctx ~render loop)
            `Workgroup
      | Workgroup_reduce -> (
          match (try_lane_all_reduce ctx ~render loop) () with
          | Some rendered -> rendered
          | None -> (
              match (try_warp_reduce ctx ~render loop) () with
              | Some rendered -> rendered
              | None ->
                  (hardware_binding ctx ~render loop)
                    ~fallback:(localize_or_serial ctx ~render loop)
                    `Workgroup))
      | Vectorized -> (
          match (try_vectorize_reduce ctx ~render loop) () with
          | Some rendered -> rendered
          | None -> (
              match (try_vectorize ctx ~render loop) () with
              | Some rendered -> rendered
              | None -> (
                  if
                    (* gh-ocannl-164: a serial loop annotated with the backend's vectorization
                       pragmas; without them the plain serial loop is the legal fallback (same
                       discipline as unbound [Grid]/[Workgroup] axes). The pragmas assert iteration
                       independence, which a loop-carried accumulation does not satisfy — an
                       accumulating body that no explicit rendering accepted always falls back to
                       the plain serial loop (gh-ocannl-468: this is what lets the autotune menu
                       propose Retype-[Vectorized] over reductions). *)
                    Low_level.has_accumulation body
                  then
                    match (try_localize_serial_reduce ctx ~render loop) () with
                    | Some rendered -> rendered
                    | None -> (serial_loop ctx ~render loop) ()
                  else
                    match B.vectorize_pragma with
                    | [] -> (serial_loop ctx ~render loop) ()
                    | _
                      when (* gh-ocannl-2762: [has_accumulation] sees a statement reading its own
                              target; a dependency between statements -- [x[0]] read in one, [x[i]]
                              written in another -- needs the affine proof the schedule oracle runs
                              for a [Vectorized] retype. Unproven, the loop renders serially rather
                              than assert independence. *)
                           not
                             (Schedule.equal_op_verdict Schedule.Op_legal
                                (Schedule.loop_iterations_independent ~plc:ctx.current_placements
                                   (Low_level.For_loop { index = i; from_; to_; body; axis }))) ->
                        (serial_loop ctx ~render loop) ()
                    | lines ->
                        (serial_loop ctx ~render
                           ~leading_doc:(separate_map hardline string lines ^^ hardline)
                           ~rendering:Render_vectorize_pragma loop)
                          ())))
      | Unrolled -> (
          (* An [Unrolled] reduction axis holds the wide local across the repeated bodies
             (gh-ocannl-639): autotune proposes [Unroll] over any small Serial loop, reduction loops
             included, and without this hook the unrolled candidate would round-trip the accumulator
             through storage on every repetition while the serial baseline widens —
             numerics-divergent candidates in one search. *)
          match (try_localize_serial_reduce ctx ~render loop) () with
          | Some rendered -> rendered
          | None ->
              (* [max 0]: a DEAD level ([to_ < from_]) unrolls to zero repetitions, and rendering
                 nothing is exactly its access-free meaning. The clamp is load-bearing rather than
                 defensive — [Base.List.init] RAISES on a negative length, so without it a dead
                 [Unrolled] level aborts codegen. gh-ocannl-693 widened the reach of that: the
                 localizer used to peel such a level and never fall through here, and now declines
                 it (a dead level must not be peeled), so this arm receives what the peel
                 refused. *)
              let copies = max 0 (to_ - from_ + 1) in
              render_loop ctx loop
                (Render_unrolled { copies })
                (fun () ->
                  separate hardline
                  @@ List.init copies ~f:(fun k ->
                      let binding =
                        string ("const " ^ B.loop_index_type)
                        ^^ pp_symbol i
                        ^^ string (" = " ^ Int.to_string (from_ + k) ^ ";")
                      in
                      group (brace_block (binding ^^ hardline ^^ (body_doc ctx ~render loop) ())))))
    in
    doc

  let pp_scan_loop ctx ~stmt ~in_loop ~index:i ~from_ ~to_ ~direction ~carried ~body :
      PPrint.document =
    let open PPrint in
    (* gh-ocannl-696: the carried state renders as two locals per entry, declared and initialized
       ahead of a serial loop -- counting down for [Backward] -- whose body ends with the rotation
       [prev = next]. Declarations, inits and the rotation go through the [Declare_local] /
       [Set_local] arms, so the state's type, precision conversions and runtime logging are exactly
       a scope local's. The scan index joins [serial_loop_stack] like a serial loop's, since a
       symbolic-extent guard inside the body must not take it for a kernel parameter. *)
    let decls =
      List.concat_map carried ~f:(fun { Low_level.prev; next; init } ->
          [
            stmt ctx ~in_loop (Low_level.Declare_local { id = prev; needs_init = false });
            stmt ctx ~in_loop (Low_level.Declare_local { id = next; needs_init = false });
            stmt ctx ~in_loop (Low_level.Set_local (prev, init));
          ])
    in
    let header =
      let ty = string ("for (" ^ B.loop_index_type) in
      match direction with
      | Low_level.Forward ->
          ty ^^ pp_symbol i ^^ string " = " ^^ PPrint.OCaml.int from_ ^^ semi ^^ space
          ^^ pp_symbol i ^^ string " <= " ^^ PPrint.OCaml.int to_ ^^ semi ^^ space ^^ string "++"
          ^^ pp_symbol i ^^ string ")"
      | Backward ->
          ty ^^ pp_symbol i ^^ string " = " ^^ PPrint.OCaml.int to_ ^^ semi ^^ space ^^ pp_symbol i
          ^^ string " >= " ^^ PPrint.OCaml.int from_ ^^ semi ^^ space ^^ string "--" ^^ pp_symbol i
          ^^ string ")"
    in
    ctx.serial_loop_stack := i :: !(ctx.serial_loop_stack);
    let body_doc =
      Exn.protect
        ~f:(fun () ->
          let doc = stmt ctx ~in_loop:true body in
          let rotation =
            List.map carried ~f:(fun { Low_level.prev; next; _ } ->
                stmt ctx ~in_loop:true (Low_level.Set_local (prev, Low_level.Get_local next)))
          in
          let doc = separate hardline (doc :: rotation) in
          if Utils.debug_log_from_routines () then index_trace i ^^ hardline ^^ doc else doc)
        ~finally:(fun () -> ctx.serial_loop_stack := List.tl_exn !(ctx.serial_loop_stack))
    in
    let pragma_doc =
      match B.barrier_loop_nounroll_pragma with
      | Some pragma
        when to_ > from_ && Low_level.contains_barrier body && Low_level.contains_if body ->
          string pragma ^^ hardline
      | _ -> empty
    in
    let loop_doc = pragma_doc ^^ group (header ^^ space ^^ brace_block body_doc) in
    brace_block (separate hardline decls ^^ hardline ^^ loop_doc)

  let pp_set ctx ~scalar ~debug_float ~stmt_ir ~tn ~idcs ~llsc ~debug : PPrint.document =
    let open PPrint in
    let ident_doc = string (get_ident tn) in
    let dims = Lazy.force tn.Tn.dims in
    let store_prec = Lazy.force tn.storage_prec in
    (* See {!C_syntax_config.volatile_serial_accumulation}: bracket [pp_scalar] so device reads in a
       serial device-memory RMW acquire expression-level volatile pointer casts. *)
    let rmw_volatile = rmw_volatile_reads ctx ~tn ~idcs llsc in
    (* gh-487 phase 2: a staging copy into an async-eligible pipelined tile renders as the backend's
       asynchronous copy — the same address arithmetic on both sides (the write-side buffer rotation
       included), byte-for-byte, so the bitwise-identity invariant is untouched; completion is the
       rotor loop's wait+barrier prefix. The eligibility pattern is exact: a raw [Get] of a
       materialized (global) node at the tile's own storage precision. Anything else — a precision
       conversion, a surviving zero-fringe ternary, a non-global source — falls through to the plain
       synchronous store, which the same barrier publishes. *)
    let async_copy_doc =
      if not (Set.mem ctx.current_async_tiles tn) then None
      else
        match (B.async_copy, llsc) with
        | Some ac, Low_level.Get (src, src_idcs)
          when Ops.equal_prec (Lazy.force src.Tn.storage_prec) store_prec
               && Tn.Placements.is_materialized_force ctx.current_placements src
                    (Site "487:async-copy-source") ->
            let offset_doc =
              (pp_pipelined_rotation ctx) ~is_write:true tn ^^ (pp_tn_offset ctx) tn (idcs, dims)
            in
            let src_offset_doc = (pp_tn_offset ctx) src (src_idcs, Lazy.force src.Tn.dims) in
            Some
              ( (fun () -> record_store_render ctx tn ~reads:[ (src.Tn.uid, 1) ] Store_plain),
                ac.ac_copy
                  ~dst:(string "&" ^^ ident_doc ^^ brackets offset_doc)
                  ~src:(string "&" ^^ string (get_ident src) ^^ brackets src_offset_doc)
                  ~bytes:(Ops.prec_in_bytes store_prec) )
        | _ -> None
    in
    match async_copy_doc with
    | Some (record_async, doc) ->
        record_async ();
        doc
    | None ->
        let prec, narrowing = store_precs ~store_prec llsc in
        let touched_flag = guarded_accum_scope ~tn ~idcs llsc in
        let (local_defs, val_doc, volatile_read_emitted), emitted_reads =
          let render () =
            capture_stmt_reads ctx (fun () ->
                let (local_defs, val_doc), volatile_read_emitted =
                  (with_volatile_accumulation_reads ctx) rmw_volatile (fun () ->
                      scalar ctx prec llsc)
                in
                let val_doc = wrap_conversion narrowing val_doc in
                let local_defs =
                  pp_local_defs ctx ~check:(Some stmt_ir, [ (prec, llsc) ]) local_defs
                in
                (local_defs, val_doc, volatile_read_emitted))
          in
          match touched_flag with
          | None -> render ()
          | Some (id, flag) ->
              let prev = Hashtbl.find ctx.touched_flags id.Low_level.scope_id in
              Hashtbl.set ctx.touched_flags ~key:id.Low_level.scope_id ~data:(flag, ref false);
              Exn.protect ~f:render ~finally:(fun () ->
                  match prev with
                  | Some prev -> Hashtbl.set ctx.touched_flags ~key:id.Low_level.scope_id ~data:prev
                  | None -> Hashtbl.remove ctx.touched_flags id.Low_level.scope_id)
        in
        record_classified_store ctx ~tn ~reads:(reads_of_uids emitted_reads) llsc;
        let offset_doc =
          (pp_pipelined_rotation ctx) ~is_write:true tn ^^ (pp_tn_offset ctx) tn (idcs, dims)
        in
        (* The volatility census (gh-ocannl-782) records this arm only where it fires. Unlike the
           accumulator arm, its predicate is not evaluated at all on a backend that requests nothing
           — the capability short-circuits it — so there is no decision there to report, and
           [volatility_summary.requested] is what says so. *)
        if volatile_read_emitted && ctx.volatility_census_enabled then
          ctx.volatility_events :=
            Site (Volatile_rmw_reads (get_ident tn)) :: !(ctx.volatility_events);
        let assignment =
          let stored_doc = store_cell ctx tn val_doc in
          group
            (ident_doc ^^ brackets offset_doc ^^ string " ="
            ^^ ifflat (space ^^ stored_doc) (nest 4 (hardline ^^ stored_doc))
            ^^ semi)
        in
        let guard_store doc =
          match touched_flag with
          | None -> doc
          | Some (_, flag) -> string ("if (" ^ flag ^ ") ") ^^ brace_block doc
        in
        let prepend_flag_decl doc =
          match touched_flag with
          | None -> doc
          | Some (_, flag) -> string ("int " ^ flag ^ " = 0;") ^^ hardline ^^ doc
        in
        if Utils.debug_log_from_routines () then
          let logged =
            logged_cell_store ctx tn ~ident_doc ~offset_doc ~store_prec ~value_doc:val_doc
              ~stmt:stmt_ir ~source:debug ~value_trace:(debug_float ctx prec llsc)
          in
          brace_block (prepend_flag_decl (after_local_defs local_defs (guard_store logged)))
        else if PPrint.is_empty local_defs && Option.is_none touched_flag then assignment
        else
          let store_doc = guard_store assignment in
          brace_block (prepend_flag_decl (after_local_defs local_defs store_doc))

  let pp_set_dynamic ctx ~scalar ~debug_float ~stmt_ir ~tn ~idcs ~dyn_axis ~dyn_value:(iv, iprec)
      ~llsc ~debug : PPrint.document =
    let open PPrint in
    (* gh-466: the scatter counterpart of the [Get_dynamic] gather — the write offset splices the
       runtime index (cast to [Ops.index_prec ()], mirroring the gather) at [dyn_axis]. The
       enclosing [If] guard (when interval analysis has not discharged it) guarantees the index is
       in range before this statement executes. *)
    if (is_swizzled ctx) tn || (is_pipelined ctx) tn then
      invalid_arg
        (Stdlib.Format.asprintf
           "C_syntax: Set_dynamic targets swizzled or pipelined node %a (dynamic offsets are not \
            swizzle-remapped)"
           Tn.Debug_name.pp (Tn.debug_name tn));
    let ident_doc = string (get_ident tn) in
    let dims = Lazy.force tn.Tn.dims in
    let store_prec = Lazy.force tn.storage_prec in
    let rmw_volatile = rmw_volatile_reads ctx ~dyn_axis ~dyn_value:iv ~tn ~idcs llsc in
    let prec, narrowing = store_precs ~store_prec llsc in
    let (offset_doc, local_defs, val_doc, volatile_read_emitted), emitted_reads =
      capture_stmt_reads ctx (fun () ->
          let (offset_doc, dyn_defs, val_defs, val_doc), volatile_read_emitted =
            (with_volatile_accumulation_reads ctx) rmw_volatile (fun () ->
                let dyn_defs, dyn_expr = scalar ctx iprec iv in
                let idx_typ = B.typ_of_prec (Ops.index_prec ()) in
                let dyn_idx_doc = string ("((" ^ idx_typ ^ ")(") ^^ dyn_expr ^^ string "))" in
                let offset_doc = pp_array_offset_dyn (idcs, dims) ~dyn_axis ~dyn_idx_doc in
                let val_defs, val_doc = scalar ctx prec llsc in
                (offset_doc, dyn_defs, val_defs, val_doc))
          in
          let val_doc = wrap_conversion narrowing val_doc in
          let local_defs =
            pp_local_defs ctx
              ~check:(Some stmt_ir, [ (iprec, iv); (prec, llsc) ])
              (dyn_defs @ val_defs)
          in
          (offset_doc, local_defs, val_doc, volatile_read_emitted))
    in
    record_classified_store ctx ~tn ~reads:(reads_of_uids emitted_reads) llsc;
    if volatile_read_emitted && ctx.volatility_census_enabled then
      ctx.volatility_events := Site (Volatile_rmw_reads (get_ident tn)) :: !(ctx.volatility_events);
    let assignment =
      let stored_doc = store_cell ctx tn val_doc in
      group
        (ident_doc ^^ brackets offset_doc ^^ string " ="
        ^^ ifflat (space ^^ stored_doc) (nest 4 (hardline ^^ stored_doc))
        ^^ semi)
    in
    if Utils.debug_log_from_routines () then
      brace_block
        (after_local_defs local_defs
           (logged_cell_store ctx tn ~ident_doc ~offset_doc ~store_prec ~value_doc:val_doc
              ~stmt:stmt_ir ~source:debug ~value_trace:(debug_float ctx prec llsc)))
    else if PPrint.is_empty local_defs then assignment
    else brace_block (local_defs ^^ hardline ^^ assignment)

  let pp_set_from_vec ctx ~scalar ~stmt_ir ~tn ~idcs ~length ~vec_unop ~arg:(arg, arg_prec) ~debug :
      PPrint.document =
    let open PPrint in
    (* Multi-element consecutive-offset write: incompatible with a swizzled layout, and staged tiles
       are only ever written by the Stage-minted scalar load nest — fail loudly rather than
       miscompile if that invariant is ever broken. *)
    if (is_swizzled ctx) tn || (is_pipelined ctx) tn then
      invalid_arg
        (Stdlib.Format.asprintf
           "C_syntax: Set_from_vec targets swizzled or pipelined node %a (row-major multi-element \
            write into an XOR-swizzled layout)"
           Tn.Debug_name.pp (Tn.debug_name tn));
    let ident_doc = string (get_ident tn) in
    let dims = Lazy.force tn.Tn.dims in
    let prec = Lazy.force tn.storage_prec in
    (* Determine argument precision based on operation homogeneity *)
    let arg_prec =
      if Ops.is_homogeneous_prec_vec_unop vec_unop then prec
        (* Homogeneous: argument uses result precision *)
      else arg_prec
    in
    let (local_defs, arg_doc), emitted_reads =
      capture_stmt_reads ctx (fun () ->
          let local_defs, arg_doc = scalar ctx arg_prec arg in
          let local_defs =
            pp_local_defs ctx ~check:(Some stmt_ir, [ (arg_prec, arg) ]) local_defs
          in
          (local_defs, arg_doc))
    in
    record_classified_store ctx ~tn ~reads:(reads_of_uids emitted_reads) arg;
    (* Generate the function call *)
    let result_doc = B.vec_unop_syntax prec vec_unop arg_doc in
    (* The vector temporary always has the full 128-bit block width: a tail store ([length] < block
       lanes) stores only the leading lanes of the fully computed block. *)
    let block_lanes = Ops.vec_unop_lanes prec in
    (* Generate assignments for each output element *)
    let vec_var = string vec_result_temporary in
    let vec_typ = string (B.vec_typ_of_prec ~length:block_lanes prec) in
    let vec_decl = vec_typ ^^ space ^^ vec_var ^^ string " = " ^^ result_doc ^^ semi in
    (* A rank-zero tensor has one cell: consume lane zero of the packed block at offset zero, just
       as a singleton tail store does. Share offsets with routine logging. *)
    let element_offset i =
      if Array.is_empty idcs then string (Int.to_string i)
      else
        match Array.last idcs with
        | Indexing.Fixed_idx idx ->
            let elem_idcs = Array.copy idcs in
            elem_idcs.(Array.length elem_idcs - 1) <- Fixed_idx (idx + i);
            pp_array_offset (elem_idcs, dims)
        | _ -> pp_array_offset (idcs, dims) ^^ string (" + " ^ Int.to_string i)
    in
    let assignments =
      let elem_assigns =
        List.init length ~f:(fun i ->
            let offset_doc = element_offset i in
            let value_doc =
              if block_lanes = 1 then
                (* A single-lane block has a scalar type, so no .v[] access *)
                vec_var
              else
                (* When the block has multiple lanes, access the vector element *)
                vec_var ^^ string (".v[" ^ Int.to_string i ^ "]")
            in
            ident_doc ^^ brackets offset_doc ^^ string " = " ^^ store_cell ctx tn value_doc ^^ semi)
      in
      separate hardline elem_assigns
    in
    if Utils.debug_log_from_routines () then
      let value_logs =
        List.init length ~f:(fun i ->
            let offset_doc = element_offset i in
            let offset_spec, offset_arg_doc = B.log_index_arg offset_doc in
            let value_base_msg =
              Printf.sprintf "%s[%s]{=%s} = %s.v[%d] = %s\n" (get_code_ident tn) offset_spec
                (log_value_spec prec) vec_result_temporary i (log_value_spec prec)
            in
            let log_args =
              offset_arg_doc
              :: log_value_args prec (load_cell ctx tn (ident_doc ^^ brackets offset_doc))
              @ log_value_args prec (string (vec_result_temporary ^ ".v[" ^ Int.to_string i ^ "]"))
            in
            log_statement ~base_message_literal:value_base_msg log_args)
      in
      let source = resolve_store_source ctx ~debug stmt_ir in
      let log_docs = store_trace ~comment:("# " ^ log_literal source ^ "\n") value_logs in
      brace_block
        (after_local_defs local_defs (vec_decl ^^ hardline ^^ log_docs ^^ hardline ^^ assignments))
    else
      (* Always a block of its own: every [Set_from_vec] names its temporary [vec_result], so two in
         one C scope would redeclare it -- and an argument with no local definitions (key and
         counter collapsed into the threefry, gh-ocannl-1498, or read from materialized nodes)
         leaves nothing else to open one. *)
      brace_block (after_local_defs local_defs (vec_decl ^^ hardline ^^ assignments))

  let pp_set_local ctx ~scalar ~debug_float ~stmt_ir (id : Low_level.scope_id) value :
      PPrint.document =
    let open PPrint in
    (* A scope-local scalar is declared at [scope_prec_of] its node (see [Declare_local] and
       [pp_scalar]'s [Local_scope]), so a self-referential update renders there too: an inlined
       narrow intermediate keeps its residency's mantissa across the whole scope instead of being
       rounded at every assignment to it.

       A [Set_local] that does NOT read its own local is an INIT — the inlined image of a separate
       source assignment — and renders as that assignment's store would: at [comp_prec] (the rng
       carve-out rides [scope_prec_of]'s storage pin), converted once into the scope's residency. A
       cast is a copy, so its store renders at storage precision ([store_precs]), and so does its
       init (gh-ocannl-1956): through [comp_prec], an f64 source would round to f32 and then to fp8,
       where the store's [double_to_fp8] is one step. The same holds for a narrowing init of a scope
       that also updates itself (gh-ocannl-2076): an accumulator opened by [s =: src] over a wider
       [src] keeps its wide residency, and its init renders at storage precision, rounding as the
       materialized store does, then widens exactly into the residency. Where scope and compute
       precision coincide (the CPU backends, non-accumulator scopes) this is the identity, and the
       store's narrowing is the part the init does not repeat (gh-ocannl-517), except for a cast,
       whose residency is its storage precision (gh-ocannl-1866); where an accumulator resides wider
       than the arithmetic (gh-ocannl-663), it preserves the initializer's own per-assignment
       rounding — e.g. a virtual bf16 node initialized by [a + b] and then reduced narrows the init
       to bf16 exactly as its materialized twin's store does, instead of leaking f32 residency into
       a different source assignment's semantics (Codex P2 round 3 on PR #396; the provenance
       boundary of gh-ocannl-639's adjacent-accumulations rule). *)
    let prec = (scope_prec_of ctx) id in
    let value_prec = set_local_value_prec ~scope_prec:prec id value in
    let volatile_reads =
      B.volatile_serial_accumulation
      && Hash_set.mem ctx.accum_scope_ids id.Low_level.scope_id
      && (not (List.is_empty !(ctx.serial_loop_stack)))
      && Option.is_some (Low_level.accum_local_update_op ~id value)
    in
    let (local_defs, value_doc), _ =
      (with_volatile_accumulation_reads ctx) ~scope_ids:[ id.Low_level.scope_id ] volatile_reads
        (fun () -> scalar ctx value_prec value)
    in
    let value_doc = wrap_conversion (B.convert_precision ~from:value_prec ~to_:prec) value_doc in
    (* A scope the localized reductions mint while rendering is in no tree the fold walks: only the
       derivation is checked for it, not the oracle's census-based precision. *)
    let minted =
      Hash_set.mem ctx.accum_scope_ids id.Low_level.scope_id
      && not (Hash_set.mem census.accum id.Low_level.scope_id)
    in
    let local_defs =
      pp_local_defs ctx
        ~check:((if minted then None else Some stmt_ir), [ (value_prec, value) ])
        local_defs
    in
    let assignment = pp_scope_id id ^^ string " = " ^^ value_doc ^^ semi in
    (* The opening [Set_local] seeds the accumulator and raises no flag. *)
    let with_touched doc =
      match Hashtbl.find ctx.touched_flags id.Low_level.scope_id with
      | Some (_, opening_seen) when not !opening_seen ->
          opening_seen := true;
          doc
      | _ -> doc ^^ touched_epilogue ctx id
    in
    if Utils.debug_log_from_routines () then
      let new_var = string log_set_local_temporary in
      let num_typ = string (B.typ_of_prec prec) in
      let decl = num_typ ^^ space ^^ new_var ^^ string " = " ^^ value_doc ^^ semi in
      let debug_val_doc, pp_args_docs = debug_float ctx value_prec value in
      let debug_val_str = log_format_of_debug debug_val_doc in
      let log_doc =
        let scope_doc = pp_scope_id id in
        let comment_base_msg =
          "# local " ^ doc_to_string scope_doc ^ " := "
          ^ log_literal (doc_to_string value_doc)
          ^ "\n"
        in
        let value_base_msg =
          Printf.sprintf "%s{=%s} = %s = %s\n" (doc_to_string scope_doc) (log_value_spec prec)
            (log_value_spec prec) debug_val_str
        in
        store_trace ~comment:comment_base_msg
          [
            log_statement ~base_message_literal:value_base_msg
              (log_value_args prec scope_doc @ log_value_args prec new_var @ pp_args_docs);
          ]
      in
      let assignment' = with_touched (pp_scope_id id ^^ string " = " ^^ new_var ^^ semi) in
      brace_block
        (after_local_defs local_defs (decl ^^ hardline ^^ log_doc ^^ hardline ^^ assignment'))
    else if PPrint.is_empty local_defs then with_touched assignment
    else brace_block (local_defs ^^ hardline ^^ with_touched assignment)

  let pp_if ctx ~render ~stmt_ir ~cond:(c, cprec) ~body : PPrint.document =
    let open PPrint in
    (* Guarded statement (axis-types proposal §2): [body] executes iff [cond] is nonzero -- C's [if]
       tests exactly that. A guard controlling a recognized scope-local accumulation or a serial
       device-memory RMW ([Set] or [Set_dynamic]) is part of its accumulating loop (gh-ocannl-820,
       gh-ocannl-2474). Keep the context expression-local, and only while already inside a serial
       loop. *)
    let controlled_scopes, controls_rmw =
      if B.volatile_serial_accumulation && not (List.is_empty !(ctx.serial_loop_stack)) then
        (controlled_accumulation_targets ctx) body
      else ([], false)
    in
    let cond_prec = comp_prec cprec in
    let (local_defs, cond_doc), _ =
      (with_volatile_accumulation_reads ctx)
        ~scope_ids:controlled_scopes
        ((not (List.is_empty controlled_scopes)) || controls_rmw)
        (fun () -> render.scalar ctx cond_prec c)
    in
    let cond_doc = condition_doc ~cond_prec cond_doc in
    let local_defs = pp_local_defs ctx ~check:(Some stmt_ir, [ (comp_prec cprec, c) ]) local_defs in
    let body_doc =
      let ctx = { ctx with dominating_accum_guards = (c, cprec) :: ctx.dominating_accum_guards } in
      match !(ctx.current_localized_zero_seed) with
      | Some seed when not seed.lzs_consumed ->
          (* An [If] reached before localization conditionally guards the closing store, so it
             cannot consume a whole-node zero. Guards *inside* a recognized reduction are rebuilt
             only after the enclosing loop has already consumed the seed. *)
          let saved = !(ctx.current_localized_zero_seed) in
          ctx.current_localized_zero_seed := None;
          Exn.protect
            ~f:(fun () -> render.stmt ctx ~in_loop:true body)
            ~finally:(fun () -> ctx.current_localized_zero_seed := saved)
      | None | Some _ -> render.stmt ctx ~in_loop:true body
    in
    let if_doc = group (string "if (" ^^ cond_doc ^^ string ") " ^^ brace_block body_doc) in
    if PPrint.is_empty local_defs then if_doc else brace_block (local_defs ^^ hardline ^^ if_doc)

  let rec pp_ll ctx ?(in_loop = false) (c : Low_level.t) : PPrint.document =
    let open PPrint in
    match c with
    | Low_level.Noop -> empty
    | Seq (c1, c2) ->
        pp_seq ctx ~stmt:(fun ctx ~in_loop c -> (pp_ll ctx) ~in_loop c) ~in_loop ~stmt_ir:c c1 c2
    | For_loop { index; from_; to_; body; axis } ->
        let render =
          { stmt = (fun ctx ~in_loop c -> (pp_ll ctx) ~in_loop c); scalar = pp_scalar }
        in
        pp_for_loop ctx ~render ~in_loop ~index ~from_ ~to_ ~body ~axis
    | Scan_loop { index; from_; to_; direction; carried; body } ->
        pp_scan_loop ctx
          ~stmt:(fun ctx ~in_loop c -> (pp_ll ctx) ~in_loop c)
          ~in_loop ~index ~from_ ~to_ ~direction ~carried ~body
    | Zero_out tn ->
        let first_touch = not (Hash_set.mem ctx.zero_out_seen tn.Tn.uid) in
        Hash_set.add ctx.zero_out_seen tn.Tn.uid;
        if first_touch && (not in_loop) && (zero_out_loop_redundant ctx) tn then
          (* First-touch, executed once at function scope: the declaration's [= {0}] already covers
             it. A later [Zero_out tn], or one reached inside a loop, is a real re-zero and falls
             through to emit the zeroing loop below. *)
          empty
        else
          (pp_ll ctx) ~in_loop
            (Low_level.loop_over_dims (Lazy.force tn.dims) ~body:(fun idcs ->
                 Set { tn; idcs; llsc = Constant 0.0; debug = get_code_ident tn ^ " := 0" }))
    | Set { tn; idcs; llsc; debug } ->
        pp_set ctx ~scalar:pp_scalar
          ~debug_float:(fun ctx prec sc -> (debug_float ctx) prec sc)
          ~stmt_ir:c ~tn ~idcs ~llsc ~debug
    | Set_dynamic { tn; idcs; dyn_axis; dyn_value; llsc; debug } ->
        pp_set_dynamic ctx ~scalar:pp_scalar
          ~debug_float:(fun ctx prec sc -> (debug_float ctx) prec sc)
          ~stmt_ir:c ~tn ~idcs ~dyn_axis ~dyn_value ~llsc ~debug
    | Comment message ->
        if Utils.debug_log_from_routines () then
          log_statement ~base_message_literal:("COMMENT: " ^ log_literal message ^ "\n") []
        else string "/* " ^^ string message ^^ string " */"
    | Staged_compilation callback -> callback ()
    | Set_from_vec { tn; idcs; length; vec_unop; arg; debug } ->
        pp_set_from_vec ctx ~scalar:pp_scalar ~stmt_ir:c ~tn ~idcs ~length ~vec_unop ~arg ~debug
    | Set_local (id, value) ->
        pp_set_local ctx ~scalar:pp_scalar
          ~debug_float:(fun ctx prec sc -> (debug_float ctx) prec sc)
          ~stmt_ir:c id value
    | Declare_local { id = { tn = { storage_prec = _; _ }; _ } as id; needs_init } ->
        (record_accumulation_scope ctx) id;
        let scope_prec = (scope_prec_of ctx) id in
        let num_typ = string ((scope_decl_type ctx) id) in
        let init_zero =
          (* Runtime instrumentation prints both the old and new values for [Set_local]. Even when
             the computation itself writes this local before reading it ([needs_init = false]), the
             debug print therefore observes the declaration's value first. Initialize in debug
             builds so instrumentation does not introduce an undefined read (and backend-specific
             garbage) into an otherwise well-defined computation. *)
          if needs_init || Utils.debug_log_from_routines () then
            let prefix, postfix = B.convert_precision ~from:Ops.int32 ~to_:scope_prec in
            string " = " ^^ string prefix ^^ string "0" ^^ string postfix
          else empty
        in
        num_typ ^^ space ^^ pp_scope_id id ^^ init_zero ^^ semi
    | Workgroup_barrier -> (
        match B.barrier_syntax with
        | Some s -> string s
        | None ->
            invalid_arg
              "C_syntax.pp_ll: unexpected Workgroup_barrier on a backend without barrier_syntax \
               (Low_level.serialize_workgroup_barriers must eliminate every barrier before \
               rendering)")
    | Tile_mma { d; a; b; ta; tb; m; n; k; ldd; lda; ldb; lane; tile; fallback } ->
        render_tile_mma ctx
          ~render_fallback:(fun body -> (pp_ll ctx) ~in_loop:true body)
          ~d ~a ~b ~ta ~tb ~m ~n ~k ~ldd ~lda ~ldb ~lane ~tile ~fallback
    | If { cond; body } ->
        let render =
          { stmt = (fun ctx ~in_loop c -> (pp_ll ctx) ~in_loop c); scalar = pp_scalar }
        in
        pp_if ctx ~render ~stmt_ir:c ~cond ~body

  (* gh-ocannl-2117: every scalar rendering goes through here, so under the test seam
     {!Result_type_probes} each node the claim covers asserts its type, after its operator's bridge
     and before any store's conversion. The explicit-SIMD lanes, which render [pp_scalar_op] over
     lane operands, and integer compute precisions, whose scopes never collapse, are not probed. *)
  and pp_scalar ctx (prec : Ops.prec) (vcomp : Low_level.scalar_t) :
      local_def list * PPrint.document =
    let defs, doc = (pp_scalar_unprobed ctx) prec vcomp in
    match Result_type_probes.active () with
    | Some claim when Ops.is_float prec && claim ~prec vcomp ->
        Result_type_probes.note_emitted ();
        let what = Result_type_probes.describe ~prec vcomp in
        let typ = B.typ_of_prec (Result_type_probes.asserted_prec prec) in
        (defs, Result_type_probes.wrap B.result_type_probes ~typ ~what doc)
    | _ -> (defs, doc)

  and pp_scalar_unprobed ctx (prec : Ops.prec) (vcomp : Low_level.scalar_t) :
      local_def list * PPrint.document =
    (* Returns (local definitions, value expression) *)
    let open PPrint in
    match vcomp with
    | Local_scope
        { id = { tn = { storage_prec = _; _ }; scope_id } as id; body; orig_indices = _; mint = _ }
      ->
        (record_accumulation_scope ctx) id;
        let scope_prec = (scope_prec_of ctx) id in
        let num_typ = string ((scope_decl_type ctx) id) in
        let zero =
          let prefix, postfix = B.convert_precision ~from:Ops.int32 ~to_:scope_prec in
          string " = " ^^ string prefix ^^ string "0" ^^ string postfix
        in
        let init_zero =
          if Low_level.reads_scope_before_set id body || Utils.debug_log_from_routines () then zero
          else empty
        in
        let decl = num_typ ^^ space ^^ pp_scope_id id ^^ init_zero ^^ semi in
        let zeroed_decl = num_typ ^^ space ^^ pp_scope_id id ^^ zero ^^ semi in
        (* A [Local_scope] body is a nested sub-computation; conservatively treat it like a loop
           body so a [Zero_out] reached through it is never mistaken for the function-scope
           first-touch that the declaration's [= {0}] covers. *)
        (* A kept scope logs its assignments, including definitions nested in an assignment
           value (gh-ocannl-2065) or in any statement's operand: a [Set], [Set_dynamic] or
           [Set_from_vec] value, a dynamic index, an [If] condition (gh-ocannl-2111). Logging
           depends on [Utils.debug_log_from_routines] alone, so no call site can render a scope
           quietly; initializing above also makes the trace's old-value read well-defined.
           Renderings that drop the definitions ([debug_float]'s display) or refuse them
           ([uniform_scalar]) are unaffected, and the SIMD and warp paths decline under logging. *)
        let body_doc, render_loops, render_stores, render_reads =
          capture_render_census ctx (fun () -> (pp_ll ctx) ~in_loop:true body)
        in
        let prefix, postfix = B.convert_precision ~from:scope_prec ~to_:prec in
        let expr = string prefix ^^ pp_scope_id id ^^ string postfix in
        let def =
          {
            reads = lazy (Low_level.local_reads body);
            decl;
            zeroed_decl;
            body = body_doc;
            render_loops;
            render_stores;
            render_reads;
          }
        in
        ([ { Low_level.Scope_order.scope = scope_id; guard = []; def = Some def } ], expr)
    | Get_local id ->
        let scope_prec = (scope_prec_of ctx) id in
        let prefix, postfix = B.convert_precision ~from:scope_prec ~to_:prec in
        let expr = string prefix ^^ pp_scope_id id ^^ string postfix in
        (* A read of a sibling definition's local: it runs wherever this read is evaluated
           (gh-ocannl-2145). *)
        ([ { Low_level.Scope_order.scope = id.scope_id; guard = []; def = None } ], expr)
    | Get_merge_buffer (source, idcs) ->
        let tn = source in
        let dims = Lazy.force tn.dims in
        let from_prec = Lazy.force tn.storage_prec in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let offset_doc = pp_array_offset (idcs, dims) in
        let ptr_doc =
          if !(ctx.volatile_accumulation_reads) then begin
            (record_volatile_read ctx) ();
            parens
              (string
                 ("(" ^ B.buffer_prefix ^ "volatile " ^ B.typ_of_prec from_prec ^ "*)merge_buffer"))
          end
          else string "merge_buffer"
        in
        let expr = string prefix ^^ ptr_doc ^^ brackets offset_doc ^^ string postfix in
        ([], expr)
    | Get (tn, idcs) ->
        record_read_render ctx tn;
        let ident_doc = string (get_ident tn) in
        let dims = Lazy.force tn.dims in
        let from_prec = Lazy.force tn.storage_prec in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let offset_doc =
          (pp_pipelined_rotation ctx) ~is_write:false tn ^^ (pp_tn_offset ctx) tn (idcs, dims)
        in
        let expr =
          string prefix
          ^^ load_cell ctx tn ((pp_device_read_ptr ctx) tn ident_doc ^^ brackets offset_doc)
          ^^ string postfix
        in
        ([], expr)
    | Get_dynamic { tn; idcs; dyn_axis; dyn_value = iv, iprec } ->
        record_read_render ctx tn;
        (* gh-343: a guarded dynamic gather. The dynamic index is spliced into the row-major offset
           at [dyn_axis] as an integer; the enclosing [Where] guard (when interval analysis has not
           discharged it against proven bounds) guarantees it is in range before this load is
           evaluated (C ternary short-circuits). Cast to [Ops.index_prec ()] so the index tracks the
           same width as loop counters (signed int32 normally, int64 under large_models), preventing
           truncation for very large table/vocabulary axes. *)
        if (is_swizzled ctx) tn || (is_pipelined ctx) tn then
          invalid_arg
            (Stdlib.Format.asprintf
               "C_syntax: Get_dynamic reads swizzled or pipelined node %a (dynamic offsets are not \
                swizzle-remapped)"
               Tn.Debug_name.pp (Tn.debug_name tn));
        let ident_doc = string (get_ident tn) in
        let dims = Lazy.force tn.dims in
        let from_prec = Lazy.force tn.storage_prec in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let dyn_defs, dyn_expr = (pp_scalar ctx) iprec iv in
        let idx_typ = B.typ_of_prec (Ops.index_prec ()) in
        let dyn_idx_doc = string ("((" ^ idx_typ ^ ")(") ^^ dyn_expr ^^ string "))" in
        let offset_doc = pp_array_offset_dyn (idcs, dims) ~dyn_axis ~dyn_idx_doc in
        let expr =
          string prefix
          ^^ load_cell ctx tn ((pp_device_read_ptr ctx) tn ident_doc ^^ brackets offset_doc)
          ^^ string postfix
        in
        (dyn_defs, expr)
    | Constant c ->
        let from_prec = Ops.double in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let c_str = B.constant_literal prec c in
        let expr =
          (* The sign BIT, not [c < 0.]: an unparenthesized [-0.0] beside a subtraction would render
             as [--0.0]. *)
          if String.is_empty prefix && Float.ieee_negative c && not Float.(c = neg_infinity) then
            string "(" ^^ string c_str ^^ string ")" ^^ string postfix
          else string prefix ^^ string c_str ^^ string postfix
        in
        ([], expr)
    | Constant_bits i ->
        let from_prec = Ops.int64 in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let expr = string prefix ^^ string (Printf.sprintf "%LdLL" i) ^^ string postfix in
        ([], expr)
    | Embed_index idx ->
        let from_prec = Ops.index_prec () in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let idx_doc = pp_axis_index idx in
        let idx_doc = if PPrint.is_empty idx_doc then string "0" else idx_doc in
        (* A multi-term affine renders as an unparenthesized sum; parenthesize so embedding into an
           operator context (e.g. the [/] and [%] of the gh-509 lane-extract form) cannot rebind
           terms via C precedence. *)
        let idx_doc = if affine_needs_parens idx then parens idx_doc else idx_doc in
        let expr = string prefix ^^ idx_doc ^^ string postfix in
        ([], expr)
    (* gh-ocannl-1975: at exactly [t], never [comp_prec t], which on a wide-compute backend rounds
       nothing and takes an f64 source through f32 first (gh-ocannl-1956); then into the slot. *)
    | Round_read (r, t) ->
        let defs, expr_v = (pp_scalar ctx) t (Low_level.scalar_of_read r) in
        let pre, post = B.convert_precision ~from:t ~to_:prec in
        (defs, group (string pre ^^ expr_v ^^ string post))
    | Ternop _ | Binop _ | Unop _ ->
        pp_scalar_op ~serial_loop_kernel:ctx.serial_loop_kernel
          ~capture_reads:(capture_expr_reads ctx) ~operand:(pp_scalar ctx) prec vcomp

  and debug_float ctx ?guard (prec : Ops.prec) (value : Low_level.scalar_t) :
      PPrint.document * PPrint.document list =
    (* Returns (value expression doc, list of arguments for printf). The expression doc is a
       routine-log format fragment: its conversions are spelled with [log_conversion_marker], so a
       caller splices it through [log_format_of_debug], never [doc_to_string]. A value's conversion
       and arguments follow its precision ([log_value_spec], [log_value_args]): the [uint4x32]
       operand of a [Uint4x32_to_prec_uniform_lane] prints as its four lanes.

       [guard] (archive/docs/proposals/stage-b-where-debug-oob-guard.md; regression test
       arrayjit/test/test_stage_b_where_debug.ml): when [Some cond_c] (a real C boolean expression),
       any array dereference produced here is only safe when [cond_c] holds, so its printf value
       argument is short-circuited as [(cond_c ? read : 0)]. This mirrors the runtime [Where]
       ternary's short-circuiting and closes the only debug-logging path that would otherwise
       dereference a conditionally-evaluated branch (e.g. the Stage B unit-solve then-branch
       producer read) out of bounds -- the same hazard gh-343 fixed for the sibling [Get_dynamic]
       gather. Only the dereferencing argument is gated; the displayed expression doc is
       unchanged. *)
    let open PPrint in
    let value_conv prec = braces (string ("=" ^ log_conversion (log_value_spec prec))) in
    match value with
    | Local_scope { id; _ } ->
        (* Not printing the inlined definition: (1) code complexity; (2) don't overload the debug
           logs. *)
        (debug_float ctx) prec @@ Get_local id
    | Get_local id ->
        let scope_prec = (scope_prec_of ctx) id in
        let prefix, postfix = B.convert_precision ~from:scope_prec ~to_:prec in
        let v_doc = string prefix ^^ pp_scope_id id ^^ string postfix in
        (v_doc ^^ value_conv prec, log_value_args prec v_doc)
    | Get_merge_buffer (source, idcs) ->
        let tn = source in
        let dims = Lazy.force tn.dims in
        let from_prec = Lazy.force tn.storage_prec in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let offset_doc = pp_array_offset (idcs, dims) in
        let offset_spec, offset_arg_doc = B.log_index_arg offset_doc in
        let access_doc =
          string prefix ^^ string "merge_buffer" ^^ brackets offset_doc ^^ string postfix
        in
        let expr_doc =
          string prefix ^^ string "merge_buffer"
          ^^ brackets (string (log_conversion offset_spec))
          ^^ string postfix ^^ value_conv prec
        in
        (expr_doc, offset_arg_doc :: log_value_args ?guard prec access_doc)
    | Get (tn, idcs) ->
        let ident_doc = string (get_ident tn) in
        let dims = Lazy.force tn.dims in
        let from_prec = Lazy.force tn.storage_prec in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let offset_doc =
          (pp_pipelined_rotation ctx) ~is_write:false tn ^^ (pp_tn_offset ctx) tn (idcs, dims)
        in
        let log_offset_doc = pp_array_offset (idcs, dims) in
        let offset_spec, offset_arg_doc = B.log_index_arg log_offset_doc in
        let access_doc =
          string prefix ^^ load_cell ctx tn (ident_doc ^^ brackets offset_doc) ^^ string postfix
        in
        (* The message names the node by its code name, the access reads its identifier. *)
        let expr_doc =
          string prefix
          ^^ string (get_code_ident tn)
          ^^ brackets (string (log_conversion offset_spec))
          ^^ string postfix ^^ value_conv prec
        in
        (expr_doc, offset_arg_doc :: log_value_args ?guard prec access_doc)
    | Get_dynamic { tn; dyn_value = iv, iprec; _ } ->
        (* gh-343: do NOT dereference the table in debug logs. A [Where]'s [debug_float] collects
           all three branch values as printf arguments evaluated unconditionally, so returning the
           raw [table[((idx_typ)(idx))]] access here would read out of bounds for ids the
           surrounding guard is meant to exclude. Log the (always-safe) dynamic index value instead.
           The index is a number: a [uint4x32] gather (the packed RNG draws a lane block by a
           computed index) shows it as a [single], not as a converted [uint4x32] block. *)
        let shown_prec = match prec with Uint4x32_prec _ -> Ops.single | _ -> prec in
        let prefix, postfix = B.convert_precision ~from:iprec ~to_:shown_prec in
        let _defs, idx_e = without_render_census ctx (fun () -> (pp_scalar ctx) iprec iv) in
        let idx_doc = string prefix ^^ idx_e ^^ string postfix in
        let label = string (get_code_ident tn ^ "@dyn_idx") in
        (label ^^ value_conv shown_prec, log_value_args shown_prec idx_doc)
    | Constant c ->
        let from_prec = Ops.double in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        (string prefix ^^ string (B.constant_literal prec c) ^^ string postfix, [])
    | Constant_bits i ->
        let from_prec = Ops.int64 in
        let prefix, postfix = B.convert_precision ~from:from_prec ~to_:prec in
        let expr = string prefix ^^ string (Printf.sprintf "%LdLL" i) ^^ string postfix in
        (expr, [])
    | Embed_index idx ->
        let idx_doc = pp_axis_index idx in
        let idx_doc = if PPrint.is_empty idx_doc then string "0" else idx_doc in
        (* Parenthesize multi-term affines, mirroring [pp_scalar]. *)
        ((if affine_needs_parens idx then parens idx_doc else idx_doc), [])
    | Ternop (op, (v1, v1_prec), (v2, v2_prec), (v3, v3_prec)) ->
        let ps =
          Low_level.operand_eval_precisions ~eval:prec (Ops.Ternop op)
            (Array.map [| v1_prec; v2_prec; v3_prec |] ~f:comp_prec)
        in
        let v1_prec = ps.(0) and v2_prec = ps.(1) and v3_prec = ps.(2) in
        let v1_doc, idcs1, v2_doc, idcs2, v3_doc, idcs3 =
          match op with
          | Ops.Where ->
              (* Short-circuit array-read leaves on the live [Where] condition so debug
                 value-logging never dereferences a conditionally-evaluated branch out of bounds
                 (the Stage B unit-solve then-branch producer read; gh-343's hazard class for the
                 sibling [Get_dynamic]). The displayed ternary is unchanged -- only the
                 dereferencing printf arguments are gated: then-reads under [cond], else-reads under
                 [!cond], each AND-composed with any enclosing [guard] so nested/triangular range
                 guards compose. [cond_c] is rendered twice -- via [pp_scalar] for the real C guard
                 expression here, and via [debug_float] for the annotated display below. *)
              let _cond_defs, cond_c =
                without_render_census ctx (fun () -> (pp_scalar ctx) v1_prec v1)
              in
              let cond_c = condition_doc ~cond_prec:v1_prec cond_c in
              (* Conditions reaching a Where here are pure index/value comparisons (range guards,
                 in_range) with no Local_scope, so [_cond_defs] is empty. Even if a future condition
                 inlined a Local_scope, dropping the redundant re-definition is safe: the local is
                 already bound by the assignment computation that precedes the log statement (the
                 same invariant debug_float's Local_scope arm relies on). *)
              let compose outer c =
                match outer with None -> c | Some g -> parens (g ^^ string " && " ^^ c)
              in
              let then_guard = compose guard cond_c in
              let else_guard = compose guard (parens (string "!" ^^ parens cond_c)) in
              let v1_doc, idcs1 = (debug_float ctx) ?guard v1_prec v1 in
              let v1_doc = condition_doc ~cond_prec:v1_prec v1_doc in
              (* condition: decoded to float only where [condition_decodes_to_single] requires it,
                 matching [pp_scalar_op_at] and leaving [idcs1] unchanged. It is evaluated whenever
                 the enclosing branch is reached, so its array reads (a nested [Where] condition may
                 contain a [Get]) are gated by the incoming [guard] -- not by [cond_c], which the
                 condition itself computes. At the top level [guard = None], so this is a no-op for
                 the common pure-index-comparison case. *)
              let v2_doc, idcs2 = (debug_float ctx) ~guard:then_guard prec v2 in
              (* then: result precision, gated by [cond] *)
              let v3_doc, idcs3 = (debug_float ctx) ~guard:else_guard prec v3 in
              (* else: result precision, gated by [!cond] *)
              (v1_doc, idcs1, v2_doc, idcs2, v3_doc, idcs3)
          | _ ->
              let v1_doc, idcs1 = (debug_float ctx) ?guard v1_prec v1 in
              let v2_doc, idcs2 = (debug_float ctx) ?guard v2_prec v2 in
              let v3_doc, idcs3 = (debug_float ctx) ?guard v3_prec v3 in
              (v1_doc, idcs1, v2_doc, idcs2, v3_doc, idcs3)
        in
        (B.ternop_syntax prec op v1_doc v2_doc v3_doc, idcs1 @ idcs2 @ idcs3)
    | Binop (Ops.ToPowOf, (base, _), (Constant exponent, _))
      when Ops.is_float prec && Float.is_finite exponent && Float.is_integer exponent ->
        let base_doc, idcs = (debug_float ctx) ?guard prec base in
        (integer_power_doc ~prec base_doc exponent, idcs)
    | Binop (op, (v1, v1_prec), (v2, v2_prec)) -> (
        match Ops.binop_conditionality op with
        (* A projection displays its selected operand alone, exactly as [pp_scalar] emits it. *)
        | Ops.Only_first -> (debug_float ctx) ?guard prec v1
        | Ops.Only_second -> (debug_float ctx) ?guard prec v2
        | Ops.Both_operands | Ops.Gated_second ->
            let ps =
              Low_level.operand_eval_precisions ~eval:prec (Ops.Binop op)
                (Array.map [| v1_prec; v2_prec |] ~f:comp_prec)
            in
            let v1_doc, idcs1 = (debug_float ctx) ?guard ps.(0) v1 in
            let v2_doc, idcs2 = (debug_float ctx) ?guard ps.(1) v2 in
            (B.binop_syntax prec op v1_doc v2_doc, idcs1 @ idcs2))
    | Round_read (r, t) ->
        let v_doc, idcs = (debug_float ctx) ?guard t (Low_level.scalar_of_read r) in
        let pre, post = B.convert_precision ~from:t ~to_:prec in
        (PPrint.(string pre ^^ v_doc ^^ string post), idcs)
    | Unop (op, (v, v_prec)) ->
        let ps =
          Low_level.operand_eval_precisions ~eval:prec (Ops.Unop op) [| comp_prec v_prec |]
        in
        let v_doc, idcs = (debug_float ctx) ?guard ps.(0) v in
        (B.unop_syntax prec op v_doc, idcs)

  let compile_main ctx llc : PPrint.document = (pp_ll ctx) llc

  (** Construct a complete, independent context before any rendering begins. The argument's
      placements and traced store are mandatory, including for body-only rendering. [grid_loops],
      with their extents, are the Grid loops a serialized workgroup staging wraps the kernel in; the
      loop ranges bind them too. *)
  let render_ctx_of ~grid_loops ~name (proc : Low_level.optimized) =
    let {
      Low_level.traced_store;
      llc;
      optimize_ctx;
      workgroup_shared;
      simdgroup_fragments;
      swizzled;
      pipelined;
      _;
    } =
      proc
    in
    let placements = optimize_ctx.Low_level.placements in
    let touched_tns = Low_level.touched_tns_in_order llc in
    let store_order = store_order ~touched_tns ~traced_store in
    let lane_selected_writes = Low_level.lane_selected_writes llc in
    let inserted_collectives =
      lazy
        (Low_level.inserted_collectives ~reassociable:Online_softmax.reassociable_local
           ~warp_size:B.warp_size llc)
    in
    let hardware_axes = Low_level.hardware_axes llc in
    let loop_ranges =
      List.fold grid_loops ~init:(Low_level.loop_ranges llc) ~f:(fun env (sym, ext) ->
          Affine.Loop_ranges.bind env sym (0, ext - 1))
    in
    let active_slots =
      List.filter_map hardware_axes ~f:(fun a ->
          if Option.is_some (bound_register a) && a.ha_extent > 1 then Some (a.ha_kind, a.ha_slot)
          else None)
      |> List.dedup_and_sort ~compare:Poly.compare
    in
    let deferred_lanes =
      List.filter_map hardware_axes ~f:(fun a ->
          if Low_level.equal_axis_type a.ha_axis Low_level.Workgroup_reduce && B.warp_size > 0 then
            Some a.ha_index
          else None)
    in
    (* gh-487 phase 2: which pipelined tiles stage asynchronously — backend hook present, no kernel
       logging (logged [Set]s read the written value back, which an in-flight copy cannot provide),
       and an element size the hardware copies at the alignment plain shared declarations guarantee
       (4/8 bytes: element-type alignment; sub-4-byte tiles keep the portable form, and 16-byte
       elements are excluded until a rendering guarantees 16-byte destination alignment — see
       {!type-async_copy_syntax}). Per-tile, not per-statement: the rotor loop's wait+barrier prefix
       keys on the same set, so a tile with only ineligible statements merely pays a redundant
       wait. *)
    let async_tiles =
      match B.async_copy with
      | Some _ when not (Utils.debug_log_from_routines ()) ->
          Map.keys pipelined
          |> List.filter ~f:(fun tn ->
              match Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec) with
              | 4 | 8 -> true
              | _ -> false)
          |> Set.of_list (module Tn)
      | _ -> Set.empty (module Tn)
    in
    let ctx =
      {
        current_placements = placements;
        current_traced_store = traced_store;
        current_kernel_name = name;
        serial_loop_kernel = is_serial_loop_kernel llc;
        touched_tns;
        store_order;
        lane_selected_writes;
        inserted_collectives;
        volatile_accumulation_reads = ref false;
        volatile_accumulation_scope_stack = ref [];
        volatile_read_observers = ref [];
        volatile_accumulation_scopes = Hash_set.create (module Int);
        rendered_accumulation_scopes = Hash_set.create (module Int);
        volatility_events = ref [];
        current_hardware_axes = hardware_axes;
        current_loop_ranges = loop_ranges;
        dominating_accum_guards = [];
        current_workgroup_shared = workgroup_shared;
        current_thread_axes = [];
        current_active_slots = active_slots;
        current_kernel_llc = llc;
        current_deferred_lanes = deferred_lanes;
        current_simdgroup_fragments = simdgroup_fragments;
        rendered_simdgroup_fragments = ref (Set.empty (module Tn));
        unscoped_simdgroup_fragments = ref (Set.empty (module Tn));
        emitted_mma_triples = ref [];
        current_swizzled = swizzled;
        widest_vector_bytes = ref 0;
        current_pipelined = pipelined;
        current_async_tiles = async_tiles;
        active_mma_accumulator = ref None;
        current_parallel_grid = Set.empty (module Indexing.Symbol);
        current_grid_private = Map.empty (module Indexing.Symbol);
        current_local_ptr_alias = Set.empty (module Tn);
        zero_out_seen = Hash_set.create (module Int);
        current_localized_zero_seed = ref None;
        serial_loop_stack = ref [];
        accum_scope_ids = Hash_set.copy census.accum;
        store_source =
          (if not (Array.is_empty B.procs) then lazy (get_batch_store_source ())
           else lazy (Low_level.store_source_printer ~reserved:is_emitter_temp_ident [| llc |]));
        mma_census_enabled = !(mma_census_enabled ());
        mma_census = mma_census ();
        mma_scope_census = mma_scope_census ();
        mma_emitted_census = mma_emitted_census ();
        peel_census_enabled = ref !(peel_census_enabled ());
        peel_census = peel_census ();
        render_census_enabled = render_census_enabled ();
        render_loop_census = render_loop_census ();
        render_store_census = render_store_census ();
        render_stmt_reads = ref None;
        peel_scope_depth = ref 0;
        peeled_scope_ids = Hash_set.create (module Int);
        touched_flags = Hashtbl.create (module Int);
        volatility_census_enabled = !(volatility_census_enabled ());
        volatility_census = volatility_census ();
        volatility_requested = volatility_requested ();
        grid_census_enabled = !(grid_census_enabled ());
        grid_census = grid_census ();
        grid_pool_available = grid_pool_available ();
      }
    in
    (* The pool-parallel Grid analysis reads the placements, the kernel name and the Grid census
       cells, none of the facts it decides, so it runs over the context before they are filled
       in. *)
    let parallel_grid, grid_private, local_ptr_alias = (collect_parallel_grid ctx) llc in
    (* gh-ocannl-959: the kernel's thread identity, and the bindings judged before rendering. A
       [Workgroup_reduce] lane is left to its own rendering where the warp shuffle may own it; on cc
       the outermost pool-parallel Grid loops bind their chunks the way a register binds threads. *)
    let thread_axes =
      List.filter_map hardware_axes ~f:(fun a ->
          if
            Option.is_some (bound_register a)
            || (Poly.equal a.ha_kind `Grid && Set.mem parallel_grid a.ha_index)
          then Some (a.ha_index, (a.ha_kind, a.ha_slot))
          else None)
    in
    {
      ctx with
      current_parallel_grid = parallel_grid;
      current_grid_private = grid_private;
      current_local_ptr_alias = local_ptr_alias;
      current_thread_axes = thread_axes;
    }

  let create_render_ctx = render_ctx_of ~grid_loops:[]

  (* The two cells of a render context that [arrayjit/test/test_render_context] reaches into: its
     negative control clears the zero-out record mid-emission, and its collection-bracket check
     reads the peel census switch. *)
  let zero_out_seen ctx = ctx.zero_out_seen
  let peel_census_enabled ctx = ctx.peel_census_enabled

  (* The [restrict_keyword] qualifier of a kernel pointer to [tn], or none where [tn] is among the
     kernel's {!Low_level.lane_selected_writes}: there one lane stores cells that the workgroup's
     other lanes read after a barrier, and a no-alias pointer licenses the compiler to treat the
     memory as this thread's alone. nvrtc's sm_80..sm_90 code generation did exactly that on CUDA's
     pad-masked tensorized conv seeds (gh-ocannl-1598): every lane but 0 kept the value its own
     zeroing nest had stored in a register across the barrier and lane 0's store-back, and the
     companion reading the conv output saw zeros in the last row it zeroed. *)
  let lane_restrict ~lane_selected tn =
    if List.mem lane_selected tn ~equal:Tn.equal then "" else B.restrict_keyword ^ " "

  let derive_kparams ctx ~llc ~alias_candidates ~(merge_node : Tn.t option) ~idx_params =
    let placements = ctx.current_placements in
    let lane_selected = ctx.lane_selected_writes in
    (* The materialized in-context nodes the kernel's code touches, in [store_order] (canonical
       across fresh builds, gh-ocannl-1473), with their per-param pointer declaration (used by the
       [`Per_param] style). Touched, not merely stored (gh-ocannl-1391, ahrefs/ocannl#1387):
       parameter names come from [get_ident], whose disambiguation visits the code, so a store entry
       the code never touches would be declared under a name nothing disambiguated -- two such nodes
       with one label are a duplicate parameter, which a kernel compiled alone (the isolated
       per-kernel instrument) cannot get past. Every node [Low_level.touched_tns_in_order] lists is
       one [get_ident] visits. A [Staged_compilation] callback's accesses are invisible to both, so
       a kernel holding one keeps every stored entry. *)
    let touched, untouched = ctx.store_order in
    let classify tn =
      let backend_info, is_param =
        let plc = placements in
        if Tn.Placements.is_virtual_force plc tn (Site "334:kernel-param-virtual-query") then
          ("Virt", false)
        else if Tn.Placements.is_in_context_force placements tn (Site "46:kernel-param-in-context")
        then ("Ctx", true)
        else if Tn.Placements.is_materialized_force plc tn (Site "335:kernel-param-global") then
          ("Global", true)
        else if Tn.Placements.known_not_materialized plc tn then ("Local", false)
        else assert false
      in
      Tn.add_backend_info tn (Sexp.Atom backend_info);
      is_param
    in
    (* Every stored entry is classified (the [backend_info] annotation), touched or not. *)
    let classified = List.map (touched @ untouched) ~f:(fun tn -> (tn, classify tn)) in
    let candidates =
      if Low_level.has_staged_compilation llc then classified
      else List.take classified (List.length touched)
    in
    let ptr_params : (string * Tn.t) list =
      List.filter_map candidates ~f:(fun (tn, is_param) ->
          if not is_param then None
          else (
            (* Assignments lowering rewrites every alias-view access to a parent access, and the
               slice-alias gate above refuses any access of a view the code still makes
               (gh-ocannl-1485), so what can reach here is a view the code does not touch: an
               untouched store entry, which a staged-compilation routine keeps as a parameter. With
               [restrict_keyword] an aliased parameter pair is a miscompile rather than a redundant
               pointer. Fail loudly (gh-ocannl-164). *)
            if Tn.is_alias tn then
              invalid_arg
                (Stdlib.Format.asprintf
                   "C_syntax.compile_proc: alias view %a as a kernel parameter: accesses must be \
                    rewritten to the buffer-owning parent (aliased parameters would falsify the \
                    restrict qualifier)"
                   Tn.Debug_name.pp (Tn.debug_name tn));
            (* gh-ocannl-489: an aliasing candidate may be placed at bytes overlapping another
               parameter's by the link-time liveness planner, so its pointer must not promise
               [restrict] -- whether a candidate pair actually shares bytes is unknowable at codegen
               time. A node one lane writes for its workgroup does not either ([lane_restrict]). *)
            let restrict_ =
              if Hash_set.mem alias_candidates tn then "" else lane_restrict ~lane_selected tn
            in
            Some
              (B.typ_of_prec (Lazy.force tn.Tn.storage_prec) ^ " *" ^ restrict_ ^ get_ident tn, tn)))
    in
    (* [`Per_param]: one typed pointer param per node (C/CUDA, byte-identical to before). [`Pooled
       n]: [n] byte-pointer pool params + one slot table (Metal binding fix). *)
    let kparams : (string * kparam_source) list =
      match B.ptr_param_style with
      | `Per_param -> List.map ptr_params ~f:(fun (decl, tn) -> (decl, Kparam_ptr tn))
      | `Pooled n_pools -> (
          match ptr_params with
          | [] -> []
          | _ ->
              let slabs =
                List.init n_pools ~f:(fun i ->
                    (Printf.sprintf "char* __pool%d" i, Kparam_pool_slab i))
              in
              let slots =
                ( Printf.sprintf "const %s* __pool_slots" (pool_slot_msl_typ ()),
                  Kparam_pool_slots (List.map ptr_params ~f:snd) )
              in
              slabs @ [ slots ])
    in
    let idx_params =
      List.map idx_params ~f:(fun s ->
          (B.arg_int_prefix ^ Indexing.symbol_ident s.Indexing.static_symbol, Static_idx s))
    in
    let log_file_param =
      if Utils.debug_log_from_routines () then
        match B.log_channel with
        | Log_file { param_typ; param_name } | Log_id { param_typ; param_name } ->
            [ (param_typ ^ " " ^ param_name, Log_file_name) ]
        | Log_os _ -> []
      else []
    in
    let merge_param =
      Option.(
        to_list
        @@ map merge_node ~f:(fun tn ->
            ("const " ^ B.typ_of_prec (Lazy.force tn.storage_prec) ^ " *merge_buffer", Merge_buffer)))
    in
    (* gh-ocannl-1473: in a fixed order of kinds, each kind in its own canonical order -- the static
       indices in binding order, the node pointers (or the pools, then the slot table) in
       [store_order]. Not sorted by spelling: a node's identifier, and a static index's, can carry
       its minted number ([n99_w], [i12]), and a decimal string sort of those reorders two of them
       whenever a fresh build's numbers straddle a power of ten. *)
    (ptr_params, log_file_param @ merge_param @ idx_params @ kparams)

  type validated_llc = Validated_llc of Low_level.t [@@unboxed]
  type rotor_checked_llc = Rotor_checked_llc of Low_level.t [@@unboxed]

  type launch_plan = {
    lp_proc : Low_level.optimized;
    lp_launch : Low_level.launch_dims;
    lp_grid_loops : (Indexing.symbol * int) list;
    lp_minted_bound_names : string list;
  }

  type rendered_proc_body = {
    rb_raw_main_doc : PPrint.document;
    rb_part_docs : PPrint.document list;
    rb_suppressed_simdgroup_fragments : Set.M(Tn).t;
    rb_emitted_mma_triples : (Ops.prec * Ops.prec * Ops.prec) list;
    rb_widest_vector_bytes : int;
  }

  type local_storage_plan = {
    sp_heap : Set.M(Tn).t;
    sp_scratch_frame : (int * (int * int) Map.M(Tn).t) option;
    sp_scratch_arrays : (int * int) Map.M(Tn).t;
  }

  type proc_headers = {
    ph_params : (string * kparam_source) list;
    ph_func_header : PPrint.document;
    ph_mma_prologue : PPrint.document;
    ph_part_name : int -> string;
    ph_part_header : int -> PPrint.document;
    ph_call_args : string;
    ph_touched_idents : string list;
  }

  let shared_total_elems ctx tn =
    Tn.num_elems tn
    *
    match Map.find ctx.current_pipelined tn with
    | Some { Low_level.pt_depth; _ } -> pt_depth
    | None -> 1

  (* Step 1: exit gates and [collapse_exact_scopes]. *)
  let validate_and_collapse ~name ~idx_params ~workgroup_shared ~placements llc :
      validated_llc * bool =
    (* gh-ocannl-678: backends without hardware workgroups/shared memory lower workgroup-shared
       staging and explicit barriers to serial loop-fissioned C code rather than rejecting at
       compile. Bare CPU [Tile_mma] schedules (including hoisted CPU register tiles in
       [simdgroup_fragments] with no shared storage and no explicit barrier) stay on the CPU
       fork-join path. *)
    let serial_workgroup_staging =
      serial_workgroup_lowering
      && ((not (Set.is_empty workgroup_shared)) || Low_level.contains_explicit_barrier llc)
    in
    (* gh-ocannl-686: the routine name reaches the emitted [void <name>(] verbatim, so it must
       already be a legal, non-reserved identifier. Mangling it HERE would leave the caller's symbol
       lookup and artifact names pointing at the pre-mangling spelling, so the caller owns the
       normalization ({!kernel_ident}, applied once at each backend's [compile] entry) and this is
       the check that it happened -- a backend that skips it fails here, naming the routine, instead
       of handing its compiler a source it rejects as an OCANNL bug. *)
    if not (String.equal name (kernel_ident name)) then
      invalid_arg
        (Printf.sprintf
           "C_syntax.compile_proc: routine name %S is not a legal C identifier for this backend \
            (reserved word, builtin, or illegal character) -- the backend must pass it through \
            C_syntax.kernel_ident first, which would give %S"
           name (kernel_ident name));
    (* gh-ocannl-584: scope purity, the pipeline's EXIT gate ([Low_level.optimize_proc] is the entry
       one) — this catches what a schedule transform constructs, which the entry gate cannot see.
       Checked ahead of the schedule validation and NOT transported as an [Illegal_schedule]: an
       impure scope body is malformed IR that no schedule choice can rescue, so declining candidates
       around it would only hide the defect. *)
    Low_level.validate_scope_bodies llc;
    (* gh-ocannl-1973: a local nothing binds renders as an undeclared identifier, so the backend
       compiler would be the one to report it, against text the user never wrote. Exit-only: the
       shape is what a pass leaves behind (a hoist or rename that misses a reader), and this is
       where all of them have run. *)
    Low_level.validate_local_binders ~site:"C_syntax.compile_proc" llc;
    Low_level.validate_scan_loops placements llc;
    (* gh-ocannl-1485: the exit gate of the slice-alias invariant ([optimize_proc] holds the entry
       one), for what a schedule transform constructs and for an as-written routine that never went
       through [optimize]. Covers every access, not only the kernel parameters below, which noticed
       a [Zero_out] of a view only where the view became a parameter (gh-ocannl-1475). *)
    Low_level.validate_no_slice_aliases ~site:"C_syntax.compile_proc" llc;
    (* gh-ocannl-1739: the exit gate of the operand-precision invariant ([optimize_proc] holds the
       entry one, gh-ocannl-1709), for the optimizer's own output, what a schedule transform
       constructs, and an as-written routine that never went through [optimize]. *)
    Low_level.validate_operand_precisions ~site:"C_syntax.compile_proc" llc;
    (* gh-ocannl-1238: with this backend's shuffle width, so the validator sees the barriers the
       warp-shuffle and lane all-reduce renderings insert, not only the IR's own. Under
       [serial_workgroup_staging], the hoisted grid/workgroup launch runs every top-level statement
       per workgroup thread, so GPU write-coverage validation ([~fork_join:false]) applies. *)
    Low_level.validate_parallel_classified ~warp_size:B.warp_size
      ~reassociable:Online_softmax.reassociable_local
        (* gh-ocannl-1458: a backend binding no hardware [Grid] index renders each [Grid] loop as a
           joined pool dispatch (or a serial loop), so code outside [Grid] loops runs once. *)
      ~fork_join:
        (Option.is_none (B.hardware_index ~kind:`Grid ~slot:0) && not serial_workgroup_staging)
      placements llc;
    (* gh-ocannl-1887: past the gates, which judge what the caller built, and ahead of the render
       context, so that every analysis below reads the tree that renders. *)
    let llc = collapse_exact_scopes llc in
    (* gh-ocannl-2258: the exit gate of the guarded-read invariant ([optimize_proc] holds the entry
       one), which [speculable_select]'s blends and [gate_entries]' hoisting rely on: it sees the
       inliner's guarded replays, CSE's shared definitions and what a schedule transform builds. On
       the tree that renders, after the collapse (a single-assignment scope renders inline, where a
       gate's test short-circuits it) and ahead of the launch-extent guards (which only add
       [If]s). *)
    Low_level.validate_guarded_reads ~site:"C_syntax.compile_proc" ~static_indices:idx_params llc;
    (* gh-ocannl-2213: again, on the tree that renders, in the order it renders: an explicit
       declaration must precede its accesses across this backend's hoisted definitions too, and a
       conditional definition's declarations stay inside its [if]. After the collapse, whose scopes
       render as expressions where they stand; the gate above judged the caller's tree and names the
       scope bodies it built. *)
    let oracle = scope_order_oracle ~serial_loop_kernel:(is_serial_loop_kernel llc) in
    Low_level.validate_local_binders ~site:"C_syntax.compile_proc"
      ~emission:(Low_level.Scope_order.emission oracle)
      llc;
    if !(scope_order_oracles_enabled ()) then
      scope_order_oracles () := (name, (oracle, llc)) :: !(scope_order_oracles ());
    (Validated_llc llc, serial_workgroup_staging)

  (* Step 2: pipelined-tile rotor check. *)
  let check_rotors ~pipelined (Validated_llc llc) : rotor_checked_llc =
    (* gh-487 sanity: the rotation renders off the rotor loop's serial counter; a schedule that
       later retyped the rotor to a hardware axis would otherwise silently freeze the buffer
       selection at copy 0 ([serial_loop_stack] only tracks serial loops). Checked before serial
       workgroup lowering eliminates hardware axes, so a non-Serial rotor still declines identically
       on CPU and GPU. *)
    (if not (Map.is_empty pipelined) then
       let check_rotor index axis =
         Map.iteri pipelined ~f:(fun ~key:tn ~data:{ Low_level.pt_rotor; _ } ->
             if Indexing.equal_symbol index pt_rotor then
               match axis with
               | Low_level.Serial -> ()
               | _ ->
                   raise
                     (Schedule_outcome.Cause_at
                        ( Schedule_outcome.Backend_codegen,
                          Schedule.pipeline_violation_cause ~site:"C_syntax.compile_proc"
                            (Schedule.Rotor_not_serial { tile = tn; rotor = pt_rotor; axis }) )))
       in
       let rec scan () (llc : Low_level.t) =
         match llc with
         | Low_level.For_loop { index; axis; body; _ } ->
             check_rotor index axis;
             scan () body
         (* Statement positions only: [Scan_loop], [Tile_mma.fallback] and scalars are not
            entered. *)
         | Scan_loop _ | Tile_mma _ -> ()
         | other -> Low_level.fold_stmt_children ~stmt:scan ~scalar:(fun () _ -> ()) ~init:() other
       in
       scan () llc);
    Rotor_checked_llc llc

  (* Step 3: workgroup barrier serialization or hardware launch-extent guards. *)
  let prepare_launch ~serial_workgroup_staging (Rotor_checked_llc llc) (proc : Low_level.optimized)
      : launch_plan =
    if serial_workgroup_staging then
      let lp_launch = Low_level.launch_dims llc in
      let scope_prec = scope_prec_in ~accum_scope_ids:census.accum in
      let { Low_level.sw_proc; sw_grid_loops; sw_minted_tns } =
        Low_level.serialize_workgroup_barriers ~scope_prec
          ~set_local_value_prec:(fun id value ->
            set_local_value_prec ~scope_prec:(scope_prec id) id value)
          ~reassociable:Online_softmax.reassociable_local { proc with llc }
      in
      {
        lp_proc = sw_proc;
        lp_launch;
        lp_grid_loops = sw_grid_loops;
        lp_minted_bound_names = List.map sw_minted_tns ~f:get_ident;
      }
    else
      (* Launch-extent guards (construct-then-fold, axis-types proposal §2), only for kinds this
         backend binds in hardware -- the serial fallback iterates the true extent. *)
      let llc =
        Low_level.guard_annotated_extents
          ~should_guard:(fun kind -> Option.is_some (B.hardware_index ~kind ~slot:0))
          llc
      in
      let lp_launch = Low_level.launch_dims llc in
      { lp_proc = { proc with llc }; lp_launch; lp_grid_loops = []; lp_minted_bound_names = [] }

  (* Step 4: render context, hardware-binding race check, and kernel parameters. *)
  let prepare_render ~name ~merge_node ~idx_params (launch_plan : launch_plan) =
    let proc = launch_plan.lp_proc in
    let ctx = render_ctx_of ~grid_loops:launch_plan.lp_grid_loops ~name proc in
    (refuse_unseparated_thread_write ctx)
      ~site:"C_syntax.compile_proc: the hardware binding of the kernel's Grid/Workgroup axes"
      ~deferred:ctx.current_deferred_lanes;
    let ptr_params, params =
      derive_kparams ctx ~llc:proc.Low_level.llc
        ~alias_candidates:proc.Low_level.optimize_ctx.Low_level.alias_candidates ~merge_node
        ~idx_params
    in
    (ctx, ptr_params, params)

  (* Step 5: routine-logging prologue (file open + initial parameter state) and epilogue. *)
  let routine_logging_docs ~merge_node params : PPrint.document * PPrint.document =
    let open PPrint in
    let open_doc =
      match (Utils.debug_log_from_routines (), B.log_channel) with
      | true, Log_file { param_name; _ } ->
          string "FILE* log_file = NULL;" ^^ hardline
          ^^ string ("if (" ^ param_name ^ ") ")
          ^^ brace_block (string ("log_file = fopen(" ^ param_name ^ ", \"w\");"))
          ^^ hardline
      | _ -> hardline
    in
    let prologue =
      if Utils.debug_log_from_routines () then
        let debug_init_doc =
          string "/* Debug initial parameter state. */"
          ^^ hardline
          ^^ separate_map hardline
               (fun (p_name_and_type, source) ->
                 match source with
                 | Merge_buffer ->
                     let merge_tn = Option.value_exn ~here:[%here] merge_node in
                     let base_msg =
                       Printf.sprintf "%s &[%d] = %%p\n" p_name_and_type (Tnode.num_elems merge_tn)
                     in
                     log_statement ~base_message_literal:base_msg
                       [ string @@ "(" ^ B.buffer_prefix ^ "void*)merge_buffer" ]
                 | Kparam_serial_scratch _ | Log_file_name -> empty
                 | Kparam_ptr tn ->
                     let base_msg =
                       Printf.sprintf "%s &[%d] = %%p\n" p_name_and_type (Tnode.num_elems tn)
                     in
                     let ident_doc = string (get_ident tn) in
                     log_statement ~base_message_literal:base_msg
                       [ string ("(" ^ B.buffer_prefix ^ "void*)") ^^ ident_doc ]
                 | Static_idx s ->
                     let base_msg = Printf.sprintf "%s = %%d\n" p_name_and_type in
                     let ident_doc = pp_symbol s.static_symbol in
                     log_statement ~base_message_literal:base_msg [ ident_doc ]
                 | Kparam_pool_slab _ | Kparam_pool_slots _ ->
                     (* Pooled (Metal): the per-node pointers are materialized as locals in the pool
                        prologue and logged at their first [Set]; the pool bases / slot table
                        themselves are not separately logged here. *)
                     empty)
               params
        in
        open_doc ^^ debug_init_doc ^^ hardline
      else open_doc
    in
    let epilogue =
      match (Utils.debug_log_from_routines (), B.log_channel) with
      | true, Log_file _ ->
          hardline ^^ string "if (log_file) { fclose(log_file); log_file = NULL; }" ^^ hardline
      | _ -> empty
    in
    (prologue, epilogue)

  (* Step 6: pooled-pointer prologue (Metal). *)
  let pooled_pointer_prologue ctx ~ptr_params : PPrint.document =
    let open PPrint in
    (* Pooled (Metal) prologue: build the local pool-base array from the bound pool params, then
       form each materialized node's typed pointer from its slot. Indices match the
       [Kparam_pool_slots] order (= [ptr_params]). The rest of the body indexes [get_ident tn]
       exactly as in the per-param style. *)
    match B.ptr_param_style with
    | `Per_param -> empty
    | `Pooled n_pools when not (List.is_empty ptr_params) ->
        let pools_decl =
          Printf.sprintf "%schar* __pools[%d] = { %s };" B.buffer_prefix n_pools
            (String.concat ~sep:", " (List.init n_pools ~f:(Printf.sprintf "__pool%d")))
        in
        let defs =
          (* The derived per-node pointers address disjoint slab sub-ranges, and the kernel body
             accesses nodes only through them (never through the pool bases), which is all the
             restrict qualifier asserts (gh-ocannl-164). The liveness planner (gh-ocannl-489)
             preserves the disjointness for pooled backends: they use segment-granularity liveness,
             under which any two nodes accessed by ONE kernel have overlapping live spans and are
             therefore never placed at overlapping offsets. A node one lane writes for its workgroup
             stays unqualified as in the per-param style ([lane_restrict]). *)
          let lane_selected = ctx.lane_selected_writes in
          List.mapi ptr_params ~f:(fun k (_decl, tn) ->
              let typ = B.typ_of_prec (Lazy.force tn.Tn.storage_prec) in
              Printf.sprintf "%s%s* %s%s = (%s%s*)(__pools[__pool_slots[%d]] + __pool_slots[%d]);"
                B.buffer_prefix typ (lane_restrict ~lane_selected tn) (get_ident tn) B.buffer_prefix
                typ (2 * k)
                ((2 * k) + 1))
        in
        string "/* Pool base pointers. */"
        ^^ hardline
        ^^ separate_map hardline string (pools_decl :: defs)
        ^^ hardline
    | `Pooled _ -> empty

  (* Step 7: main render (with optional outlining) and volatility census flush. *)
  let render_main ctx ~serial_workgroup_staging ~grid_loops llc : rendered_proc_body =
    let open PPrint in
    (* gh-ocannl-1603: an outlined kernel's main logic is its parts, rendered in program order on
       this one context, so every occurrence-level fact ([zero_out_seen], the census) flows from one
       part to the next exactly as through a single rendering. Not under routine logging, whose
       [log_file] is a local of the kernel's own frame. *)
    let outlined_groups =
      if serial_workgroup_staging then None
      else
        match B.outline_part_weight () with
        | Some part when part > 0 && not (Utils.debug_log_from_routines ()) ->
            Kernel_outline.groups ~part (Low_level.flat_lines [ llc ])
        | _ -> None
    in
    (* Render before declarations so accepted marked-fragment regions can suppress their otherwise
       dead scalar local arrays. Declining/debug paths leave the set empty and keep the arrays. *)
    let rb_raw_main_doc, rb_part_docs =
      if serial_workgroup_staging then (
        let saved_stack = !(ctx.serial_loop_stack) in
        ctx.serial_loop_stack := List.rev_map grid_loops ~f:fst @ saved_stack;
        let wg_doc =
          Exn.protect
            ~f:(fun () -> (pp_ll ctx) ~in_loop:(not (List.is_empty grid_loops)) llc)
            ~finally:(fun () -> ctx.serial_loop_stack := saved_stack)
        in
        (wg_doc, []))
      else
        match outlined_groups with
        | None -> ((compile_main ctx) llc, [])
        | Some groups ->
            ( empty,
              List.map groups ~f:(fun group -> (compile_main ctx) (Low_level.unflat_lines group)) )
    in
    ctx.volatility_requested := B.volatile_serial_accumulation;
    if ctx.volatility_census_enabled then
      ctx.volatility_census :=
        List.map !(ctx.volatility_events) ~f:(function
          | Accumulation id ->
              ( ctx.current_kernel_name,
                if Hash_set.mem ctx.volatile_accumulation_scopes id.scope_id then
                  Volatile_accumulation_reads (scope_local_ident id)
                else Plain_accumulator (scope_local_ident id) )
          | Site site -> (ctx.current_kernel_name, site))
        @ !(ctx.volatility_census);
    {
      rb_raw_main_doc;
      rb_part_docs;
      rb_suppressed_simdgroup_fragments =
        Set.diff !(ctx.rendered_simdgroup_fragments) !(ctx.unscoped_simdgroup_fragments);
      rb_emitted_mma_triples = !(ctx.emitted_mma_triples);
      rb_widest_vector_bytes = !(ctx.widest_vector_bytes);
    }

  (* Step 8: function-scope declared local/shared arrays in canonical [store_order]. *)
  let declared_locals ctx ~(rendered_body : rendered_proc_body) =
    let grid_privatized =
      Map.fold ctx.current_grid_private
        ~init:(Set.empty (module Tn))
        ~f:(fun ~key:_ ~data acc -> List.fold data ~init:acc ~f:Set.add)
    in
    let plc = ctx.current_placements in
    let touched, untouched = ctx.store_order in
    List.filter_map (touched @ untouched) ~f:(fun tn ->
        Option.some_if
          ((not
              (Tn.Placements.is_virtual_force plc tn (Site "333:local-decl-virtual-query")
              || Tn.Placements.is_materialized_force plc tn
                   (Site "336:local-decl-materialized-query")))
          (* Privatized to a pool-parallel [Grid] loop: declared per chunk inside that loop's body
             instead (see [parallel_grid_loop]). *)
          && (not (Set.mem grid_privatized tn))
          && not (Set.mem rendered_body.rb_suppressed_simdgroup_fragments tn))
          (tn, Hashtbl.find_exn ctx.current_traced_store tn))

  (* Step 9: shared-tile poisoning and grid-loop wrap under [serial_workgroup_staging]. *)
  let wrap_main ctx ~serial_workgroup_staging ~grid_loops ~declared raw_main_doc : PPrint.document =
    let open PPrint in
    if serial_workgroup_staging then
      (* Poison every declared workgroup-shared tile with 0xFF bytes (quiet NaN for every float
         format, non-zero sentinel for integers) on entry to each workgroup: derived from [declared]
         so the poisoned set cannot drift from the declared set (gh-ocannl-678). *)
      let poison_docs =
        List.filter_map declared ~f:(fun (tn, _) ->
            if Set.mem ctx.current_workgroup_shared tn then
              let total_bytes =
                shared_total_elems ctx tn * Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec)
              in
              Some (string (shared_poison_line ~ident:(get_ident tn) ~total_bytes))
            else None)
      in
      let inner_doc =
        match poison_docs with
        | [] -> raw_main_doc
        | _ -> separate hardline poison_docs ^^ hardline ^^ raw_main_doc
      in
      List.fold_right grid_loops ~init:inner_doc ~f:(fun (sym, ext) body ->
          group
            (string ("for (" ^ B.loop_index_type)
            ^^ pp_symbol sym ^^ string " = 0; " ^^ pp_symbol sym ^^ string " <= "
            ^^ PPrint.OCaml.int (ext - 1)
            ^^ string "; ++" ^^ pp_symbol sym ^^ string ") " ^^ brace_block body))
    else raw_main_doc

  (* Step 10: heap-spilled locals and serial device scratch-frame plan. *)
  let plan_local_storage ctx ~(launch : Low_level.launch_dims) ~declared : local_storage_plan =
    let workgroup_shared = ctx.current_workgroup_shared in
    let private_arrays =
      List.filter_map declared ~f:(fun (tn, _) ->
          Option.some_if (not (Set.mem workgroup_shared tn)) tn)
    in
    (* gh-ocannl-1669: the function-scope arrays past the stack budget are heap arrays, freed after
       the main logic. On backends without [shared_decl_prefix], workgroup-shared tiles are plain
       function-scope arrays too and share the same stack budget. *)
    let sp_heap =
      match B.shared_decl_prefix with
      | Some _ -> heap_locals ~budget:routine_stack_locals_bytes private_arrays
      | None ->
          let bytes tn =
            (if Set.mem workgroup_shared tn then shared_total_elems ctx tn else Tn.num_elems tn)
            * Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec)
          in
          heap_locals ~bytes ~budget:routine_stack_locals_bytes (List.map declared ~f:fst)
    in
    (* A single private array left in a CUDA depot can still cost a copy per resident thread. Once
       the combined frame exceeds the budget, give all of its arrays device slices. *)
    let sp_scratch_frame =
      let one = Array.for_all ~f:(Int.equal 1) in
      if one launch.grid && one launch.block then
        Option.bind (B.serial_device_scratch_budget ()) ~f:(fun budget ->
            let overflow () =
              invalid_arg "serial device scratch frame exceeds addressable memory"
            in
            let bytes, frame =
              List.fold private_arrays
                ~init:(0, Map.empty (module Tn))
                ~f:(fun (used, frame) tn ->
                  let elems = Tn.num_elems tn in
                  let width = Ops.prec_in_bytes (Lazy.force tn.Tn.storage_prec) in
                  if elems < 0 || elems > Int.max_value / width then overflow ();
                  let size = elems * width in
                  let align = Ops.buffer_alignment in
                  let padding = (align - (used % align)) % align in
                  if used > Int.max_value - padding - size then overflow ();
                  let offset = used + padding in
                  (offset + size, Map.set frame ~key:tn ~data:(offset, size)))
            in
            Option.some_if (bytes > budget) (bytes, frame))
      else None
    in
    let sp_scratch_arrays =
      Option.value_map sp_scratch_frame ~default:(Map.empty (module Tn)) ~f:snd
    in
    { sp_heap; sp_scratch_frame; sp_scratch_arrays }

  (* Step 11: local/shared array declarations, outlined local-array parameters, and heap frees. *)
  let local_declarations ctx ~(storage_plan : local_storage_plan) ~declared :
      PPrint.document * (string * string) list * PPrint.document =
    let open PPrint in
    let { sp_heap = heap; sp_scratch_arrays = scratch_arrays; _ } = storage_plan in
    let shared_decl tn =
      let total_elems = shared_total_elems ctx tn in
      let typ = B.typ_of_prec @@ Lazy.force tn.storage_prec in
      match B.shared_decl_prefix with
      | Some prefix ->
          (* Workgroup-shared placement (axis-types proposal §3): one tile per workgroup instead of
             one per thread. [= {0}] is not allowed for shared declarations, so zero-initialization
             stays as explicit [Zero_out] code (never elided for shared nodes; see
             [zero_out_loop_redundant]); shared placements otherwise keep the backend's default
             layout (no [aligned_local_attr]).

             A [Swizzle_b128] tile or any rank >= 2 shared array whose non-power-of-two minor dim is
             a 16-byte multiple (bank-padded tiles such as 12/36/68 f32 as well as unpadded
             non-power-of-two 16B-multiple tiles such as 12/24/48 f32, gh-ocannl-1842) is the
             exception: row starts must stay 16-byte aligned for [ldmatrix] (gh-ocannl-481 item 3)
             and 128-bit [LDS.128] loads, whereas nvcc drops to element alignment on
             non-power-of-two shared arrays without the attribute. The GNU attribute spelling is
             understood by every compiler that has a shared address space here (nvcc, hipcc, MSL's
             clang). *)
          (match (swizzle_of ctx) tn with
            | Some Low_level.Swizzle_b128 -> string "__attribute__((aligned(16))) "
            | Some Low_level.Swizzle_elem -> empty
            | None ->
                let dims = Lazy.force tn.Tn.dims in
                let n = Array.length dims in
                if
                  n >= 2
                  &&
                  let c = dims.(n - 1) in
                  c > 0
                  && c land (c - 1) <> 0
                  && c * Ops.prec_in_bytes (Lazy.force tn.storage_prec) % 16 = 0
                then string "__attribute__((aligned(16))) "
                else empty)
          ^^ string prefix ^^ string typ ^^ space
          ^^ string (get_ident tn)
          (* A pipelined tile is [pt_depth] rotating copies (gh-487); the accesses select the copy
             via [pp_pipelined_rotation]. [Schedule.check_hardware_limits] accounts the same
             multiplier. *)
          ^^ brackets (OCaml.int total_elems)
          ^^ semi ^^ hardline
      | None ->
          (* gh-ocannl-678: serial barrier-fission rendering on backends without a shared address
             space declares one plain block-scope (or heap-spilled) array per shared tile, poisoned
             on entry to each workgroup. *)
          if Set.mem heap tn then
            separate_map hardline string
              (heap_local_lines ~typ ~ident:(get_ident tn) ~elems:total_elems ~zero_init:false)
            ^^ hardline
          else
            (match (swizzle_of ctx) tn with
              | Some Low_level.Swizzle_b128 -> string "__attribute__((aligned(16))) "
              | Some Low_level.Swizzle_elem | None -> empty)
            ^^ string typ ^^ space
            ^^ string (get_ident tn)
            ^^ brackets (OCaml.int total_elems)
            ^^ semi ^^ hardline
    in
    let private_decl tn node =
      let typ = local_array_type ctx tn in
      let ident = get_ident tn in
      let zero_init = node.Low_level.zero_initialized_by_code in
      let decl =
        match Map.find scratch_arrays tn with
        | None ->
            local_array_decl
              ~alias_ptr:(Set.mem ctx.current_local_ptr_alias tn)
              ~heap:(Set.mem heap tn) ~typ ~zero_init tn
        | Some (offset, bytes) ->
            let decl =
              string
                (Printf.sprintf "%s *const %s = (%s *)(%s + %d);" typ ident typ serial_scratch_ident
                   offset)
            in
            if zero_init then
              decl ^^ hardline ^^ string (Printf.sprintf "memset(%s, 0, %d);" ident bytes)
            else decl
      in
      (decl ^^ hardline, Some (typ, ident))
    in
    (* The function-scope local arrays, in declaration order: an outlined kernel's parts reach them
       through pointer parameters of the same names (a dispatch-aliased one is already accessed
       through its pointer [ident]), so the statements render the same in a part as in place. *)
    let decl_docs, outlined_local_opts =
      List.map declared ~f:(fun (tn, node) ->
          if Set.mem ctx.current_workgroup_shared tn then (shared_decl tn, None)
          else private_decl tn node)
      |> List.unzip
    in
    let local_decls =
      string "/* Local declarations and initialization. */"
      ^^ hardline ^^ separate empty decl_docs ^^ hardline
    in
    let heap_frees =
      List.fold declared ~init:empty ~f:(fun acc (tn, _) ->
          if Set.mem heap tn then acc ^^ hardline ^^ heap_local_free tn else acc)
    in
    (local_decls, List.filter_opt outlined_local_opts, heap_frees)

  (* Step 12: final parameter list, kernel/part headers, call arguments, and MMA scratch
     prologue. *)
  let kernel_headers ctx ~avoid ~name ~launch ~params ~(storage_plan : local_storage_plan)
      ~(rendered_body : rendered_proc_body) ~outlined_locals : proc_headers =
    let open PPrint in
    let ph_params =
      match storage_plan.sp_scratch_frame with
      | None -> params
      | Some (bytes, _) ->
          params
          @ [
              ( "unsigned char *" ^ B.restrict_keyword ^ " " ^ serial_scratch_ident,
                Kparam_serial_scratch bytes );
            ]
    in
    let args_docs =
      List.mapi ph_params ~f:(fun pos (name, _) ->
          string (B.buffer_prefix ^ name ^ B.buffer_suffix ~pos))
      @ List.map B.extra_args ~f:string
    in
    (* Built once the body has rendered: whether the kernel needs [OCANNL_WIDE_VECTOR_KERNEL] is
       which vectors its renderings declared (gh-ocannl-1103). *)
    let wide = rendered_body.rb_widest_vector_bytes > 32 in
    let ph_func_header =
      string
        (if not wide then B.main_kernel_prefix
         else if String.is_empty B.main_kernel_prefix then "OCANNL_WIDE_VECTOR_KERNEL"
         else "OCANNL_WIDE_VECTOR_KERNEL " ^ B.main_kernel_prefix)
      ^^ space ^^ string "void" ^^ space ^^ string name
      ^^ nest 4 (lparen ^^ hardline ^^ separate (comma ^^ hardline) args_docs ^^ rparen)
    in
    (* gh-ocannl-1255, gh-ocannl-2372: kernel-scope scratch of the accepted tile-MMA emissions
       (Metal's converted destination boundary's per-simdgroup staging scratch), declared once
       before the main logic. *)
    let ph_mma_prologue =
      match
        B.mma_kernel_prologue
          ~workgroup_threads:(Low_level.launch_block_threads launch)
          ~triples:rendered_body.rb_emitted_mma_triples
      with
      | [] -> empty
      | lines ->
          string "/* Kernel-scope tile-MMA scratch. */"
          ^^ hardline
          ^^ separate_map hardline string lines
          ^^ hardline ^^ hardline
    in
    (* gh-ocannl-1603: an outlined kernel's parts take the kernel's own parameters and a pointer per
       function-scope local array, and the kernel calls them in order. *)
    (* A part's name is a file-scope symbol of the library, so it must name nothing else the
       library or the kernel does: another routine of the batch ([avoid]), a node of this kernel
       (a parameter or local would shadow the call), a reserved word, builtin or library name. *)
    let ph_touched_idents = List.map ctx.touched_tns ~f:get_ident in
    let taken =
      lazy (Hash_set.of_list (module String) (avoid @ routine_ident_blacklist @ ph_touched_idents))
    in
    let ph_part_name k =
      let rec free s = if Hash_set.mem (Lazy.force taken) s then free (s ^ "_") else s in
      free (Kernel_outline.part_name ~kernel:name k)
    in
    let ph_part_header k =
      string
        ((if wide then "OCANNL_WIDE_VECTOR_KERNEL " else "")
        ^ Kernel_outline.part_attribute ^ " void " ^ ph_part_name k)
      ^^ nest 4
           (lparen ^^ hardline
           ^^ separate (comma ^^ hardline)
                (args_docs
                @ List.map outlined_locals ~f:(fun (typ, ident) ->
                    string (typ ^ " *" ^ B.restrict_keyword ^ " " ^ ident)))
           ^^ rparen)
    in
    let ph_call_args =
      String.concat ~sep:", "
        (List.map ph_params ~f:(fun (decl, _) -> Kernel_outline.trailing_ident decl)
        @ List.map B.extra_args ~f:Kernel_outline.trailing_ident
        @ List.map outlined_locals ~f:snd)
    in
    {
      ph_params;
      ph_func_header;
      ph_mma_prologue;
      ph_part_name;
      ph_part_header;
      ph_call_args;
      ph_touched_idents;
    }

  (* Step 13: compose kernel body and separately compilable translation units. *)
  let assemble_units ~log_prologue ~pooled_prologue ~local_decls ~main_logic_doc ~part_docs
      ~heap_frees ~log_epilogue ~minted_bound_names ~launch ~(headers : proc_headers) =
    let open PPrint in
    let main_logic =
      string main_logic_marker ^^ hardline
      ^^
      if List.is_empty part_docs then main_logic_doc
      else
        separate_map hardline
          (fun k -> string (Printf.sprintf "%s(%s);" (headers.ph_part_name k) headers.ph_call_args))
          (List.init (List.length part_docs) ~f:Fn.id)
    in
    let body =
      log_prologue ^^ pooled_prologue ^^ local_decls ^^ headers.ph_mma_prologue ^^ main_logic
      ^^ heap_frees ^^ log_epilogue
    in
    let func_doc = headers.ph_func_header ^^ space ^^ brace_block body in
    let units =
      if List.is_empty part_docs then [ func_doc ]
      else
        (* Each unit opens with the part attribute's definition, so whichever translation unit it
           lands in can compile it; the kernel's unit declares every part it calls. *)
        let guard =
          separate_map hardline string (String.split_lines Kernel_outline.part_attribute_definition)
          ^^ hardline
        in
        List.mapi part_docs ~f:(fun k part_doc ->
            guard ^^ headers.ph_part_header k ^^ space ^^ brace_block part_doc)
        @ [
            guard
            ^^ separate_map hardline
                 (fun k -> headers.ph_part_header k ^^ semi)
                 (List.init (List.length part_docs) ~f:Fn.id)
            ^^ hardline ^^ func_doc;
          ]
    in
    ( headers.ph_params,
      units,
      List.init (List.length part_docs) ~f:headers.ph_part_name @ minted_bound_names,
      headers.ph_touched_idents,
      launch )

  (** {!compile_proc} as the separately compilable units of the kernel's definition, in emission
      order: the kernel alone, or -- outlined (gh-ocannl-1603) -- its parts, then the kernel with
      their declarations. Any partition of them into translation units compiles to the same code,
      every part being a [noinline] function the kernel calls. *)
  let compile_proc_units ?(avoid = []) ~name idx_params
      (Low_level.
         {
           traced_store = _;
           llc;
           merge_node;
           optimize_ctx;
           workgroup_shared;
           simdgroup_fragments = _;
           masked_fragments = _;
           swizzled = _;
           pipelined;
           privatized_tiles = _;
           zero_fringe = _;
           flip_candidates = _;
           spliced_rbw = _;
           source = _;
         } as proc) :
      (string * kparam_source) list
      * PPrint.document list
      * string list
      * string list
      * Low_level.launch_dims =
    let validated, serial_workgroup_staging =
      validate_and_collapse ~name ~idx_params ~workgroup_shared
        ~placements:optimize_ctx.Low_level.placements llc
    in
    let rotor_checked = check_rotors ~pipelined validated in
    let launch_plan = prepare_launch ~serial_workgroup_staging rotor_checked proc in
    let ctx, ptr_params, params = prepare_render ~name ~merge_node ~idx_params launch_plan in
    let log_prologue, log_epilogue = routine_logging_docs ~merge_node params in
    let pooled_prologue = pooled_pointer_prologue ctx ~ptr_params in
    let rendered_body =
      render_main ctx ~serial_workgroup_staging ~grid_loops:launch_plan.lp_grid_loops
        launch_plan.lp_proc.Low_level.llc
    in
    let declared = declared_locals ctx ~rendered_body in
    let main_logic_doc =
      wrap_main ctx ~serial_workgroup_staging ~grid_loops:launch_plan.lp_grid_loops ~declared
        rendered_body.rb_raw_main_doc
    in
    let storage_plan = plan_local_storage ctx ~launch:launch_plan.lp_launch ~declared in
    let local_decls, outlined_locals, heap_frees = local_declarations ctx ~storage_plan ~declared in
    let headers =
      kernel_headers ctx ~avoid ~name ~launch:launch_plan.lp_launch ~params ~storage_plan
        ~rendered_body ~outlined_locals
    in
    assemble_units ~log_prologue ~pooled_prologue ~local_decls ~main_logic_doc
      ~part_docs:rendered_body.rb_part_docs ~heap_frees ~log_epilogue
      ~minted_bound_names:launch_plan.lp_minted_bound_names ~launch:launch_plan.lp_launch ~headers

  let compile_proc ~name idx_params proc =
    let params, units, _, _, launch = compile_proc_units ~name idx_params proc in
    (params, PPrint.separate PPrint.hardline units, launch)
end

(** One driver owns naming, binding order, emission order and batch source assembly. The compiler
    callback retains ownership of its artifacts and libraries; its return value is shared by every
    batch member, and its exceptions cross this boundary unchanged -- except one whose compiler
    report points at a routine's declaration, which is re-raised as the routine NAME's failure
    ({!attribute_routine_name_failure}, gh-ocannl-707). *)
module Compile_driver
    (Config : functor
      (Input : sig
         val procs : Low_level.t array
       end)
      -> C_syntax_config) =
struct
  type 'kparams rendered = {
    entries : ('kparams * string * Low_level.launch_dims) array;
        (** Per kernel, in batch order: its parameters, its emitted name and its launch geometry. *)
    assemble : int list -> string;
        (** The source of one translation unit holding the kernels at these indices, in the given
            order: the includes, the builtins those kernels use and their definitions, conditional
            includes applied. [assemble] of every index in order is the batch source
            {!compile_batch} hands its compiler; [assemble [i]] is kernel [i]'s standalone source,
            which a kernel code cache keys on (gh-ocannl-1314). *)
    assemble_units : int list -> max_units:int -> min_unit_bytes:int -> string list;
        (** gh-ocannl-1603: the same kernels as {!assemble} as several translation units, to be
            compiled concurrently and linked into one library: their units -- a kernel, or an
            outlined kernel's parts and the kernel -- packed by size into at most [max_units]
            sources of at least about [min_unit_bytes] each ([0]: no minimum), each with its own
            prelude. One unit is [[assemble idxs]] exactly. *)
    attribute : 'a. int list -> exn -> Stdlib.Printexc.raw_backtrace -> 'a;
        (** Re-raises a failed compile of [assemble idxs] as {!compile_batch} would: attributed to a
            routine's name when the report points at one of those kernels' declarations. *)
    key_text : int -> string;
        (** Kernel [i]'s standalone source as a kernel code cache keys it (gh-ocannl-1525): its
            prelude verbatim, its definition without width-dependent wrapping and through
            {!Kernel_code_cache.canonical_kernel} -- the names it owns (symbols, scope locals, its
            nodes' identifiers, the emitter's {!minted_derivations} of them) renamed by first
            occurrence and its segment index dropped, so that an unchanged kernel keys alike
            whatever names the rest of the batch made it take. The backend adds the compiler options
            and looks the code up by the stored symbol. *)
  }

  type rendered_body = {
    texts : string list;
    bound_names : string list;
    compact_definition : string option;
  }

  (* gh-ocannl-1780: the binding-race refusal of one routine, asked of the render [compile] would
     run, with nothing compiled and no text kept. The refusal is raised twice over in rendering (at
     the kernel's Grid/Workgroup bindings in [compile_proc_units], and at a [Workgroup_reduce] level
     the warp shuffle declines, inside [pp_ll]), so the query is the render itself. *)
  let binding_race ~name bindings lowered =
    (* The check name [refuse_unseparated_thread_write] raises, spelled there as a literal because
       [render_decline_inventory] keys the renderer's declines by it. A rename there lets the
       refusal propagate from here, which [hardware_warp_shuffle]'s structural claims fail on. *)
    let binding_race_check = "hardware_binding_race" in
    let module Syntax = C_syntax (Config (struct
      let procs = [| lowered.Low_level.llc |]
    end))
    in
    let name = Syntax.kernel_ident name in
    match
      Syntax.compile_proc_units ~avoid:[ name ] ~name (Indexing.bound_symbols bindings) lowered
    with
    | _ -> None
    | exception Schedule_outcome.Cause_at (_, Schedule_outcome.Illegal_schedule { check; detail })
      when String.equal check binding_race_check ->
        Some detail

  (** Renders a batch without compiling it: the kernels are rendered by one syntax instance over the
      whole batch, exactly as {!compile_batch} renders them, so a kernel's text is the same
      whichever subset of the batch is later assembled into a translation unit. *)
  let render_batch ~names bindings lowereds ~includes ~builtins ?(conditional_includes = []) () =
    let module Syntax = C_syntax (Config (struct
      let procs = Array.map lowereds ~f:(fun l -> l.Low_level.llc)
    end))
    in
    let given_names = names in
    let names = Array.map names ~f:Syntax.kernel_ident in
    let idx_params = Indexing.bound_symbols bindings in
    let units =
      Array.map2_exn names lowereds ~f:(fun name lowered ->
          let kparams, documents, part_names, touched_idents, launch =
            Syntax.compile_proc_units ~avoid:(Array.to_list names) ~name idx_params lowered
          in
          let texts = List.map documents ~f:render_doc in
          (* Longer generated names can wrap the same expression differently. Compact the emitter's
             documents for keying, retaining hard lines such as directive boundaries. Staged
             callbacks own their layout. Metal retains [key_text] after linking, so only the
             rendered strings should escape this step. *)
          let compact_definition =
            if Low_level.has_staged_compilation lowered.Low_level.llc then None
            else
              let buf = Buffer.create (List.sum (module Int) texts ~f:String.length) in
              PPrint.ToBuffer.compact buf (PPrint.separate PPrint.hardline documents);
              Some (Buffer.contents buf)
          in
          (* The identifiers this rendering gave the kernel's nodes ([get_ident] visits exactly the
             nodes [touched_tns_in_order] lists), plus any outlined part names and minted
             workgroup-staging names. A [Staged_compilation] callback emits text this module does
             not see, so such a kernel renames none of its node identifiers. *)
          let bound_names =
            (if Option.is_some compact_definition then touched_idents else []) @ part_names
          in
          ((kparams, name, launch), { texts; bound_names; compact_definition }))
    in
    (* Each document starts at column 0 after a hard line, so rendering them apart and joining them
       with newlines gives the text of rendering them together. *)
    let rendered =
      Array.map units ~f:(fun (entry, body) -> (entry, String.concat ~sep:"\n" body.texts))
    in
    let source_of ~routine_names texts =
      Syntax.prepend_builtins_to_text ~conditional_includes ~routine_names ~includes ~builtins
        ~doc_string:(String.concat ~sep:"\n" texts) ()
    in
    let assemble idxs =
      source_of
        ~routine_names:(List.map idxs ~f:(fun i -> names.(i)))
        (List.map idxs ~f:(fun i -> snd rendered.(i)))
    in
    let assemble_units idxs ~max_units ~min_unit_bytes =
      let pieces =
        List.concat_map idxs ~f:(fun i -> List.map (snd units.(i)).texts ~f:(fun text -> (i, text)))
      in
      let total = List.sum (module Int) pieces ~f:(fun (_, text) -> String.length text) in
      let n =
        Int.min (List.length pieces)
          (Int.min max_units (if min_unit_bytes <= 0 then max_units else total / min_unit_bytes))
      in
      if n <= 1 then [ assemble idxs ]
      else
        (* Largest first onto the lightest unit (ties to the lowest index), then each unit's pieces
           back in emission order. *)
        let bins = Array.create ~len:n [] and loads = Array.create ~len:n 0 in
        List.mapi pieces ~f:(fun j piece -> (j, piece))
        |> List.stable_sort ~compare:(fun (_, (_, a)) (_, (_, b)) ->
            Int.compare (String.length b) (String.length a))
        |> List.iter ~f:(fun (j, ((_, text) as piece)) ->
            let k, _ =
              Array.foldi loads ~init:(0, Int.max_value) ~f:(fun k (best, load) l ->
                  if l < load then (k, l) else (best, load))
            in
            bins.(k) <- (j, piece) :: bins.(k);
            loads.(k) <- loads.(k) + String.length text);
        Array.to_list bins
        |> List.filter_map ~f:(fun bin ->
            if List.is_empty bin then None
            else
              let bin = List.sort bin ~compare:(fun (a, _) (b, _) -> Int.compare a b) in
              Some
                (source_of
                   ~routine_names:
                     (List.dedup_and_sort ~compare:String.compare
                        (List.map bin ~f:(fun (_, (i, _)) -> names.(i))))
                   (List.map bin ~f:(fun (_, (_, text)) -> text))))
    in
    let attribute idxs exn backtrace =
      attribute_routine_name_failure
        ~routine_names:(List.map idxs ~f:(fun i -> (names.(i), given_names.(i))))
        exn backtrace
    in
    let key_text i =
      let def = snd rendered.(i) and full = assemble [ i ] in
      let body = snd units.(i) in
      let canonical ~bound =
        Kernel_code_cache.canonical_kernel ~kernel_name:names.(i) ~bound
          ~derivations:minted_derivations ~free:Syntax.routine_ident_blacklist
      in
      (* The prelude -- includes, the builtins this kernel uses, conditional includes -- is fixed
         vocabulary, kept verbatim; only the kernel's own definition is renamed. *)
      match String.chop_suffix full ~suffix:def with
      | Some prelude ->
          let key_def = Option.value body.compact_definition ~default:def in
          prelude ^ canonical ~bound:body.bound_names key_def
      | None -> canonical ~bound:[] full
    in
    { entries = Array.map rendered ~f:fst; assemble; assemble_units; attribute; key_text }

  (* Render kernels into one source and compile it, attributing name-caused failures to the name.
     [compiles_source]: whether [compile_source] runs the vendor compiler, timed as the compile's
     [device_s] ({!Compile_cost}); false for a backend that only retains the source and compiles it
     at link (Metal), where the link's time carries it. *)
  let drive ~batch ~names bindings lowereds ~includes ~builtins ?(conditional_includes = [])
      ?(compiles_source = true) ~compile_source () =
    let module Syntax = C_syntax (Config (struct
      let procs = Array.map lowereds ~f:(fun l -> l.Low_level.llc)
    end))
    in
    let given_names = names in
    let names = Array.map names ~f:Syntax.kernel_ident in
    let idx_params = Indexing.bound_symbols bindings in
    let entries =
      Array.map2_exn names lowereds ~f:(fun name lowered ->
          let kparams, doc, launch = Syntax.compile_proc ~name idx_params lowered in
          ((kparams, name, launch), doc))
    in
    let proc_doc = PPrint.separate PPrint.hardline (List.map (Array.to_list entries) ~f:snd) in
    let source =
      Syntax.filter_and_prepend_builtins ~conditional_includes ~routine_names:(Array.to_list names)
        ~includes ~builtins ~proc_doc ()
    in
    let name =
      if batch then String.(strip ~drop:(equal_char '_') @@ common_prefix (Array.to_list names))
      else names.(0)
    in
    (* Before the call: a failed compile was still given these kernels. A backend that only retains
       the source counts them where its compiler runs (Metal's link). *)
    Compile_cost.record_kernels ~rendered:(Array.length names)
      ~compiled:(if compiles_source then Array.length names else 0);
    let result =
      try
        if compiles_source then Compile_cost.time_device (fun () -> compile_source ~name source)
        else compile_source ~name source
      with exn ->
        let backtrace = Stdlib.Printexc.get_raw_backtrace () in
        attribute_routine_name_failure
          ~routine_names:(Array.to_list (Array.zip_exn names given_names))
          exn backtrace
    in
    (result, Array.map entries ~f:fst)

  let compile ~name bindings lowered ~includes ~builtins ?conditional_includes ?compiles_source
      ~compile_source () =
    let result, entries =
      drive ~batch:false ~names:[| name |] bindings [| lowered |] ~includes ~builtins
        ?conditional_includes ?compiles_source ~compile_source ()
    in
    let kparams, name, launch = entries.(0) in
    (result, kparams, name, launch)

  let compile_batch ~names bindings lowereds ~includes ~builtins ?conditional_includes
      ?compiles_source ~compile_source () =
    drive ~batch:true ~names bindings lowereds ~includes ~builtins ?conditional_includes
      ?compiles_source ~compile_source ()
end
