(** What the compiler asks about a device: its hardware limits and tensor-unit formats, what its
    code generator can do, the static facts of its backend, and which of these the schedule cache
    keys on. The cost model, the scheduler and the tuner read a device through this description and
    need no backend for it. {!Backend_intf} includes it.

    The types and their docs are in {!Device_description_types}. *)

open Base

include module type of struct
  include Device_description_types
end

val mma_input_format_name : mma_input_format -> string
val mma_peak_provenance_string : mma_peak_provenance -> string

val sexp_of_timing_identity_key : timing_identity -> Sexp.t
(** The rendering the schedule cache's device key hashes: the toolchain signature as text -- an
    atom's own string, a list in [Sexp.to_string]'s machine layout -- inside the record's sexp. This
    is the form the field had while it carried printed text (before gh-ocannl-2826), so keys minted
    then stay the keys minted now. *)

val hip_device_workgroup_residency : hip_device_residency_query -> mp_residency_limits option
val hip_workgroup_residency_of_devices : hip_device_residency_query list -> mp_residency_limits list

val device_wavefronts_of_warp_sizes : int list -> int option list
(** Normalize raw per-device warp/wavefront widths into the deduplicated list stored in
    {!untimed_limits.device_wavefronts} (gh-ocannl-2864). Non-positive values are preserved as
    [None] rather than dropped so a device missing its width beside a known device still prevents
    assuming a single common wavefront. *)

val hip_device_wavefronts_of_devices : hip_device_residency_query list -> int option list
(** Per-device wavefronts across every queried HIP device, whether or not
    {!hip_device_workgroup_residency} classifies its LDS residency unit (gh-ocannl-2864). *)

val resident_blocks_per_mp :
  ?simdgroup_width:int -> workgroup_bytes:int -> wg_threads:int -> mp_residency_limits -> int option
(** gh-ocannl-2516 / gh-ocannl-2518: concurrent resident workgroups per multiprocessor under
    physical shared-memory, thread-slot, and block-slot caps. Charges
    [mp_workgroup_memory_reserve_bytes] per resident block (CUDA reserves it per block, not once per
    SM; 0 on HIP). Shared by [Sketch_families]'s nopad residency check and [Autotune]'s saturation
    occupancy fallback. *)

val equal_mma_format_triple :
  mma_input_format * mma_input_format * mma_input_format ->
  mma_input_format * mma_input_format * mma_input_format ->
  bool
(** Equality of the [(a-operand, b-operand, accumulator)] format triple that keys
    {!mma_capability.mma_format_tiles} and {!mma_capability.mma_staged_layouts}. All three
    components are part of the key, for the reason those fields document (gh-ocannl-545): which
    operand pair a backend supports is a function of the accumulator it is paired against. *)

(** {!mma_format_triples}, {!mma_format_triple_for_precisions} and {!mma_tile_for_precisions} prefer
    tf32 multiplicands when the policy permits them and the backend advertises that tile. The
    accumulator always has the destination's storage format. *)

val mma_format_triples :
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  (mma_input_format * mma_input_format * mma_input_format) list

val mma_format_triple_for_precisions :
  tf32_matmuls:bool ->
  mma_capability ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  (mma_input_format * mma_input_format * mma_input_format) option

val mma_tile_for_precisions :
  mma_capability ->
  a_prec:Ops.prec ->
  b_prec:Ops.prec ->
  d_prec:Ops.prec ->
  (int * int * int) option

val advertises_mma_format :
  hardware_limits -> a:mma_input_format -> b:mma_input_format -> d:mma_input_format -> bool
(** Whether the backend's tensor-core unit advertises an intrinsic tile for this [(a, b, d)] format
    triple -- [false] when it advertises the triple's operands only against another accumulator, and
    [false] when the backend has no such unit at all ([mma = None]).

    The typed way to interrogate the MMA seam ({!hardware_limits.mma}, gh-ocannl-822): callers ask
    the descriptor rather than re-deriving the [mma_format_tiles] lookup, which is easy to open-code
    with the accumulator dropped from the key. Whether a given call ultimately emits is still
    decided per call by the backend's [mma_syntax] hook plus the {!Ir.Numerics} policy; this answers
    what schedule construction and its tests can know statically. *)

val advertises_mma_format_in_scope :
  hardware_limits ->
  policy:Numerics.t ->
  scope:mma_emission_scope ->
  a:mma_input_format ->
  b:mma_input_format ->
  d:mma_input_format ->
  bool
(** Whether the advertised triple is available in this accumulator scope under an explicit numerics
    policy. This is a descriptor judgment, not a promise that a particular statement emits:
    geometry, strides, address spaces and logging can still make the backend decline it. [Mma_tf32]
    describes f32 operand storage; it requires [tf32_matmuls]. Uniform narrow triples additionally
    require the matching wide-accumulator scope when that policy is selected — for f16 also when
    {!Numerics.Fp16_auto} resolves wide on the backend ({!mma_capability.mma_f16_auto_wide},
    gh-ocannl-2195). *)

val no_codegen_capabilities : codegen_capabilities
(** Conservative implementation-facing defaults for missing and mock backends. A real C-family
    backend derives this record from its {!Ir.C_syntax.C_syntax_config}. *)

val codegen_capabilities_fingerprint : codegen_capabilities -> string
(** A stable, exhaustive rendering of a capability record under the CURRENT numerics policy: its
    flags, each precision-resolution function tabulated over every precision ({!Ops.all_precs}), and
    its mma arm table over every storage triple and emission scope (gh-ocannl-1153). It is what a
    numerics mode resolves to on this backend (gh-ocannl-1117) — the mode itself is fingerprinted by
    [Schedule_cache.numerics_tag], but what [Bf16_auto] means on HIP changed in gh-ocannl-1051 (and
    on Metal in gh-ocannl-2029), and what [Fp16_auto] means on CUDA and HIP in gh-ocannl-2195, with
    the mode unchanged, and a winner tuned under the old resolution would have replayed. Tabulating
    the function codegen calls, rather than naming the predicate behind it, makes the cache identity
    move exactly when the resolution does, on every backend, with nothing to add by hand. The record
    pattern names every field, so a field added to {!codegen_capabilities} is a compile error here
    until it is rendered (warning 9).

    [mma_operand_loads], [mma_accepts] and [mma_operand_fragments] are not rendered either
    (gh-ocannl-1254): how each operand loads, and how often, is a fixed function of the arm, which
    the [mma] row below already renders, and of each operand's transposition, space and layout,
    which are the schedule's own content and so already in its canonical digest. Rendering them
    would add no discrimination, only re-tunes.

    The fields deliberately not rendered are [mma_kernel_workgroup_bytes],
    [workgroup_allocation_alignment], [workgroup_start_alignment], [workgroup_reporting_granule],
    [lane_all_reduce_workgroup_bytes] and [warp_reduce_workgroup_bytes]: they decide whether a
    schedule FITS or how the driver reports its allocation, never what a kernel computes, and they
    are functions of the storage triples, the numerics policy and the backend, which the key already
    carries ([Schedule_cache.numerics_tag] and the backend identity), so rendering them would add no
    discrimination. An emitter change that grows the scratch is caught without it: a replayed winner
    passes the same [Schedule.check_hardware_limits_classified] gate as a fresh candidate, so one
    that no longer fits is refused there as a typed cause, which autotune answers by re-searching
    (gh-ocannl-572: over-keying is a defect too). *)

val no_untimed_limits : untimed_limits
val no_reporting_limits : reporting_limits
val no_hardware_limits : hardware_limits

(** {2 Backend capability facts (gh-ocannl-1723)}

    What the scheduler, the autotuner, the schedule cache and codegen ask about a backend, stated by
    the backend rather than read off its name. Static: answering touches no driver, unlike
    {!hardware_limits} (per device, queried from the driver) and {!codegen_capabilities} (per
    configuration). Every backend binds one of the record literals below as its
    {!Backend_intf.Backend_device_common.backend_facts} -- the installed implementation and the
    missing-toolkit placeholder ([Lowered_backend_missing]) alike, which is why the literals live
    here, in the layer both link: a test on a cc box models Metal or CUDA scheduling through the
    placeholder's facts. No literal is a [{ x with ... }] update, so a new fact is a compile error
    until every backend states it. *)

val charges_select_arm_union : backend_facts -> bool

val blends_serial_loop_selects : backend_facts -> bool
(** Whether a single-threaded serial-loop kernel blends speculable loaded-arm value selects under
    [facts]. *)

val with_select_blend : facts:backend_facts -> blend:bool -> (unit -> 'a) -> 'a
(** gh-ocannl-2326, a measurement and test seam: within [f], on the calling domain, the backend
    whose facts are physically [facts] (one of the records below) lowers and renders value selects
    under [Blend_speculable] when [blend] is true and [No_blend] otherwise. The fan-in guard
    ([Comp_lowering.lower_assignments], through {!effective_facts}) and the renderers that have a
    blend (cc, CUDA, HIP, Metal) read the same policy. Not part of the schedule cache's identity,
    nor of a lowering's: a timing run under it compiles with the cache bypassed, and compiles under
    different overrides lower separately. *)

val record_select_source : facts:backend_facts -> string -> unit
(** Record [source] emitted by the backend whose facts are physically [facts], if a matching
    {!with_select_rendering_policy} capture is active on the calling domain. *)

val with_select_rendering_policy :
  facts:backend_facts -> policy:select_blend_policy -> (unit -> 'a) -> 'a * string list
(** Run [f] with [facts]'s select policy set to [policy] and return all sources recorded via
    {!record_select_source} for [facts], in emission order (gh-ocannl-2400). *)

val with_select_rendering : facts:backend_facts -> blend:bool -> (unit -> 'a) -> 'a * string list
(** Shorthand for {!with_select_rendering_policy} with [Blend_speculable] when [blend] is true and
    [No_blend] otherwise. *)

val effective_facts : backend_facts -> backend_facts
(** [facts] under the {!with_select_blend} in effect for them, if any. *)

val binds_hardware_grid : backend_facts -> bool
val renders_on_host_pool : backend_facts -> bool

val facts_inconsistencies : backend_facts -> string list
(** The relations between facts no backend may break, as the violations found ([[]] when
    consistent): workgroup-shared placement, untuned sketch seeding and reduction sinking, the deep
    queued policy and the contended-window retry (device-dispatch timing) all presuppose a hardware
    grid, and a dialect prefixes its node identifiers exactly when its vendor headers are a GPU
    toolchain's. *)

val cc_facts : backend_facts
(** The C backends, [cc] and [multidev_cc] alike: both render on the host worker pool. *)

val cuda_facts : backend_facts
val hip_facts : backend_facts
val metal_facts : backend_facts

val metal_grid_limits : hardware_limits
(** {!no_hardware_limits} with the grid caps of every Metal device: at most 2^32 threadgroups on
    each axis (gh-ocannl-3155). [Metal_backend] copies [max_grid_x] and [max_grid_yz] from here, so
    that the launch gate is tested against the caps it runs with on a host that cannot build that
    backend. Kernels read their position as [uint3 gid [[threadgroup_position_in_grid]]]. The
    {{:https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf} Metal Shading
     Language Specification} (version 4.1, section 5.2.3.6, table 5.8, page 156) declares that
    attribute as [ushort], [uint] or a 2- or 3-vector of them, so [uint] components are the widest
    there are and positions [0 .. 2^32 - 1] the most they can tell apart. Beyond it groups would
    share a position: some cells computed twice, others never, with no error. The dispatch itself
    takes [NSUInteger] counts, and Apple documents no smaller bound on them. *)

(** {2 Cache identity of the device description (gh-ocannl-1253)}

    The schedule cache hashes the device description into its key ([Schedule_cache.codegen_tag]), so
    that two devices of one backend that construct, render or time candidates differently never
    share a winner. Not every field is such a fact: the ranking score's capacity and residency steer
    only the untimed choosers, and a stored winner is a measured schedule whose compilation and
    speed they do not change — keying on them would only force re-searches (gh-ocannl-572:
    over-keying is a defect too). So every field has a class, the way configuration keys have
    [Utils.config_key_classification]:

    - [Key]: consulted by schedule construction, codegen or timing; it enters the cache key.
    - [Untimed]: read only by the untimed choosers ([Autotune.model_default], the seeding gate,
      {!Ir.Cost_model.ranking_seconds_of}), and never by a codegen-stage module. [Autotune.tune]
      reaches a reading by two routes only: the seeded plan its search starts from, whose digest
      joins the trajectory identity, and the fallback it compiles when it does not search. The field
      itself enters neither the key nor the trajectory identity.
    - [Reporting]: advisory reporting-only constants (per-format MMA peaks and the scalar-ALU rule
      for the benchmark report's [kernel %peak] column, gh-ocannl-1092). Never read by schedule
      construction, codegen, timing, [Autotune.tune], [Autotune.model_default], or
      [Autotune.seeded_default]. Enters neither the key nor any ranking score.

    The classification IS {!limits_key}: it destructures the whole record with no [; _], so a new
    field is a compile error (warning 9) until it is classified — projected into {!Limits_key.t}, or
    declared in {!type-untimed_limits} or {!type-reporting_limits} instead. The record holds those
    two sealed, so neither has a field to read: {!val-untimed_limits} and {!val-reporting_limits}
    are the way in, and each carries an alert that this repository's root [dune] file makes an error
    and that a permitted reader waives where it reads.

    The types do not follow a reading once it is taken, and the record's sexp prints every class:
    [test/operations/limits_field_classes] holds which definitions [Autotune.tune] reaches a reading
    through. It also toggles every field — a [Key] one changes the key, any other leaves it — and
    checks that the projection renders byte-identically to the full record with its non-[Key] fields
    absent (so no stored key moved when they were added). *)

val limits_key : hardware_limits -> Limits_key.t
(** The projection the schedule cache keys on, and the classification itself: every [Key] field is
    copied, the two sealed components are bound to [_]. *)

val minimal_mma_capability : mma_capability
(** A base for [{ minimal_mma_capability with ... }] literals, so adding a field to
    {!mma_capability} touches one record instead of every mock and CPU descriptor: a 32-wide
    simdgroup with the 16×16×16 canonical tile, and no format tiles, wide-accumulator scopes, staged
    layouts or pipelining depths advertised. *)

val parse_static_properties : Sexp.t -> device_dump option
(** Reads a {!Backend_intf.Backend_device_common.static_properties} dump per its contract
    (gh-ocannl-710), or answers [None] when the sexp is not a device dump at all.

    The contract, which every backend that enumerates devices honors and this function is the single
    reader of:

    - The dump is [(<group> <entry> ...)]: an atom naming the group, then the entries. [<group>]
      ends in ["_devices"] -- and is [<backend name>_devices] -- exactly when the dump enumerates
      devices, so a dump that describes something else (an unlinked backend's
      [(<backend>_missing (error ...))], see [Lowered_backend_missing]) is distinguishable without
      guessing.
    - Every entry of a [_devices] dump is a device, and is [Sexp.message]-shaped: the atom [device]
      followed by [(key value)] pairs, ONE nesting level -- no list-of-pairs wrapper around the
      pairs. There is one entry per device, in ordinal order.
    - Every device carries at least [device_name] and [device_ordinal], and all the devices of one
      dump carry the same keys, so an entry indexes uniformly and two machines' dumps diff line by
      line.
    - The device COUNT is not a child of its own: it is the number of entries. Neither is any other
      backend-level fact -- a child that is not a device is what made a generic reader reproduce the
      backend's [num_devices] as a second, fictitious device (gh-ocannl-710).

    A dump violating the shape answers [None] rather than a partial reading: a reader that invents
    structure is worse than one that says it does not recognize the shape. Uniform keys and the
    ordinal sequence are contract too, but are not enforced here -- they are what
    [test/operations/static_properties_contract.ml] checks against each backend's real dump. *)

val simd_lane_ladder : vector_bytes:int -> elt_bytes:int -> int list

val simd_lanes_for : vector_bytes:int -> elt_bytes:int -> extent:int -> int option
(** The lane count an explicit-SIMD rendering should use for a loop of [extent] iterations over
    [elt_bytes]-wide elements on a [vector_bytes]-wide register file: the width of
    {!simd_lane_ladder} that minimizes loop trips, [None] where even the narrowest exceeds the
    extent. (The register-tiled micro-kernel searches the ladder itself: its remainder is a narrower
    register tile with less operand reuse, and {!Register_tile.default} prices that.)

    A single width would make a wider machine emit {e less} vector code than a narrower one — the
    renderings decline outright below one full vector, so widening the auto [cc_vector_bytes] from
    32 to 64 on an AVX-512 target (gh-ocannl-621 follow-up) would drop every f32 loop of extent
    8..15 to the serial fallback, and an accumulating loop loses reassociation with it, which is the
    whole point of the [Vectorized] retype. Nor is "the widest that fits" enough: at extent 40 a
    16-lane vector covers 32 columns and leaves 8 to scalar code, where 8 lanes divide the extent
    evenly — a wider register file made to run slower. Hence a ladder and a choice, not a number.

    The floor is [min vector_bytes 32] — never narrower than the width the machine used before any
    widening. Degrading past it would newly vectorize loops that used to render serially, and a
    vector accumulation reassociates, so that is a numerics change rather than a scheduling one and
    does not belong in a width default.

    Shared by the renderer ({!C_syntax}) and autotune's seeding pre-filter ([Sketch_families]) so
    the two agree on which extents are vectorizable: a stricter seeding rule would withhold
    candidates the renderer would in fact tile. *)

val simd_reduce_chains : lanes:int -> extent:int -> int

val simd_reduce_lanes_for : vector_bytes:int -> elt_bytes:int -> extent:int -> int option
(** The lane count for an ACCUMULATING [Vectorized] loop, which {!simd_lanes_for} would get wrong at
    short extents: that rendering ends in a horizontal fold whose length is the lane count itself,
    so a wider vector buys fewer updates and pays a longer dependent tail. At an f32 extent of 64,
    16 lanes save four vector updates over 8 and add eight operations to the fold — the wider width
    losing on a loop the elementwise metric would hand it. The cost mirrors the emission term for
    term, so the two cannot drift: chains and step as {!C_syntax} computes them, the serial
    leftover, and the epilogue's vector combines and scalar fold. *)
