(** OCANNL's C-family code generator, shared by the cc, CUDA, HIP and Metal backends: renders
    lowered routines as C, CUDA, HIP or MSL source through a backend's {!C_syntax_config}, and
    reports per-compile censuses of the renderings it chose. *)

open Base

(** The census types, the dialect vocabulary and {!C_syntax_config}, owned by {!C_syntax_intf}. *)
include module type of struct
  include C_syntax_intf
end

include module type of struct
  include C_identifiers
end

include module type of struct
  include Codegen_probes
end

module Source_tokens = Source_tokens

val main_logic_marker : string
(** The comment opening every kernel's main logic: its statements, or an outlined kernel's part
    calls. *)

val warp_shuffle_stages : width:Int.t -> Int.t list
(** The ordered XOR lane masks of one warp-shuffle reduction over the power-of-two [width]. *)

val integer_power_operands : Float.t -> int64 * int64 * Int.t * bool
(** An [ocannl_powi_*] exponent's operands: [|exponent|] as [(lo, hi)] words, a [shift], its sign.
*)

val pool_slot_is_64 : unit -> bool
(** Whether Metal's pooled slot table holds 64-bit entries, as it does under [large_models]. *)

val pool_slot_msl_typ : unit -> string
(** The MSL element type of the pooled slot table: [ulong] or [uint], per {!pool_slot_is_64}. *)

val routine_stack_locals_bytes : Int.t
(** Stack budget for a routine's function-scope [Local] arrays; heap-capable backends spill the
    rest. *)

val chunk_stack_locals_bytes : Int.t
(** Stack budget for one pool-parallel [Grid] chunk's privatized tiles; past it they go to the heap.
*)

val per_chunk_private_bytes_cap : Int.t lazy_t
(** The resolved [cc_grid_private_bytes_cap]: a [Grid] loop needing more per chunk stays serial. *)

val default_grid_min_updates : int
(** The default of [cc_grid_min_updates], the work floor of a pool-parallel [Grid] launch. *)

val grid_min_updates : unit -> Int.t
(** The resolved [cc_grid_min_updates]: a launch estimated below it renders serially; [0] admits
    all. *)

val grid_update_count : ?cap:int -> Low_level.t -> int
(** Estimated scalar updates of one launch of a [Grid] body, saturating at [cap]. *)

val parallel_grid_of_string : string -> [ `None | `Dispatch | `Openmp ] option
(** Parses a non-[auto] [cc_parallel_grid] mode token ([dispatch | openmp | none | false]), shared
    by {!explicit_parallel_grid} and the cc backend's probe cache. *)

val explicit_parallel_grid : unit -> [ `None | `Dispatch | `Openmp ] option
(** Config [cc_parallel_grid] as set explicitly; [None] for [auto], which resolves through the cc
    backend's compiler probe. Raises {!Utils.Invalid_config_value} on a setting outside
    [auto | dispatch | openmp | none | false]. Shared by the cc backend and the seeding's
    Grid-reachability check ([Sketch_families]). *)

val explicit_parallel_chunks : unit -> int option
(** Config [cc_parallel_chunks] as set explicitly to a positive count; [None] for auto (the default
    [0], or any count below 1), which the cc backend sizes from its worker pool. Raises
    {!Utils.Invalid_config_value} on a non-integer. Shared like {!explicit_parallel_grid}. *)

val scope_order_oracles_enabled : unit -> bool ref
(** Off by default: whether [compile_proc] records {!scope_order_oracles} (gh-ocannl-2213). *)

val scope_order_oracles : unit -> (string * (Low_level.Scope_order.oracle * Low_level.t)) list ref
(** This domain's record of the scope emission oracle each routine compiled with, and of the tree
    the emitted-order binder gate judged (after the exact-scope collapse), most recent first -- a
    test seam, so a test walks [Low_level.Access_fold]'s [Emitted] mode with its backend's own facts
    ({!Low_level.Scope_order.emission}) over the tree that renders. *)

val mma_census : unit -> (string * mma_rendering) list ref
(** This domain's [Tile_mma] census: (kernel name, rendering) entries, most recent first. *)

val mma_scope_census : unit -> string list ref
(** This domain's census of persistent-fragment scopes the fragment hook rendered, one kernel name
    each. *)

val is_tensorized_rendering : mma_rendering -> bool
(** Whether a rendering is a real tensor-core or SIMD-register-tile emission, not the scalar
    fallback. *)

val tensorization_name : tensorization -> string
(** The label a census line prints for a {!type-tensorization} state. *)

val summarize_census :
  ?fragment_scopes:int ->
  ?emitted_formats:emitted_mma list ->
  (string * mma_rendering) List.t ->
  mma_summary
(** Summarize census entries, [fragment_scopes] count and [emitted_formats] into an {!mma_summary}.
*)

val empty_mma_summary : mma_summary
(** The summary of a compile that emitted no [Tile_mma] statement. *)

val merge_mma_summaries : mma_summary List.t -> mma_summary
(** One summary of several compiles' census entries and fragment scopes together. *)

val mma_summary_string : mma_summary -> string
(** The one-line census a timing report prints: the {!type-tensorization} label, then per-rendering
    counts. *)

val with_census : (unit -> 'a) -> 'a * mma_summary
(** Run [f] collecting the [Tile_mma] census, nesting additively; return its result and summary. *)

val peel_census_enabled : unit -> bool ref
(** This domain's switch for collecting the {!peel_census}. *)

val peel_census : unit -> (string * peel_site) list ref
(** This domain's reduction-peel census: (kernel name, site) entries, most recent first. *)

val is_localized_peel : peel_site -> bool
(** Whether a site localized its accumulator into a minted scope. *)

val peel_summary_string : peel_summary -> string
(** The one-line peel census: how many sites localized, ceded or declined, and the distinct
    verdicts. *)

val with_peel_census : (unit -> 'a) -> 'a * peel_summary
(** Run [f] collecting the {!peel_census}, nesting additively; return its result and summary. *)

val loop_rendering_constructors : string list
(** Every constructor name of {!loop_rendering}, in declaration order, derived by
    [ppx_variants_conv]. *)

val loop_rendering_name : loop_rendering -> string
(** The constructor name of a {!loop_rendering} value, derived by [ppx_variants_conv]. *)

val render_census_enabled : unit -> bool ref
(** This domain's switch for collecting the per-level rendering census. *)

val render_loop_census : unit -> loop_render_entry list ref
(** This domain's per-level loop rendering census, most recent first. *)

val render_store_census : unit -> store_render_entry list ref
(** This domain's memory store rendering census, most recent first. *)

val render_summary_string : render_summary -> string
(** The one-line rendering census: rendered loop arms and store count. *)

val with_render_census : (unit -> 'a) -> 'a * render_summary
(** Run [f] collecting the per-level rendering census, nesting additively; return its result and
    summary. *)

val volatility_census_enabled : unit -> bool ref
(** This domain's switch for collecting the {!volatility_census}. *)

val volatility_census : unit -> (string * volatility_site) list ref
(** This domain's volatility census: (kernel name, site) entries, most recent first. *)

val volatility_requested : unit -> bool ref
(** Whether the backend compiling on this domain requests the volatile-read workaround. *)

val volatility_summary_string : volatility_summary -> string
(** The one-line volatility census: accumulations, and how many use the volatile-read workaround. *)

val with_volatility_census : (unit -> 'a) -> 'a * volatility_summary
(** Run [f] collecting the volatility census, nesting additively; return its result and summary. *)

val grid_summary_string : grid_summary -> string
(** The one-line Grid census: [Grid] loops rendered on the pool, and why each other one is serial.
*)

val with_compile_census : (unit -> 'a) -> 'a * compile_census
(** Run [f] collecting all five codegen censuses on this domain, nesting additively and restoring
    every cell on exit or exception; return its result and combined {!compile_census}. *)

val legality_facts : (module C_syntax_config) -> Backend_intf.legality_facts
(** The stable schedule-legality facts derived from a backend's config (gh-ocannl-1463 §3). *)

val codegen_capabilities : (module C_syntax_config) -> Backend_intf.codegen_capabilities
(** The codegen capabilities a backend's config publishes, derived from its own hooks. *)

val write_source_artifact :
  Backend_intf.backend_facts -> ?suffix:string -> name:string -> string -> string option
(** Writes a routine's rendered source as its [build_files/] artifact, under the backend's
    [source_extension], when [output_debug_files_in_build_directory] is on: the path written, or
    [None]. *)

val default_binop_syntax :
  Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document
(** The C-family layout of a binop's {!Ops.binop_c_syntax} spelling, shared by every backend. *)

val rng_binop_syntax : backend:string -> call:(String.t -> 'a) -> Ops.prec -> Ops.binop -> 'a
(** Render an RNG binop (the Threefry variants, the uniform lane conversion) as its builtin's call.
*)

val printf_support_unless_uniform : unit -> bool
(** [full_printf_support] for a [%g]-capable dialect: true unless [prefer_backend_uniformity] is
    set. *)

val source_mentions : marker:string -> string -> bool
(** Whether [source]'s code tokens (not comments or literals) contain [marker]'s tokens in sequence.
*)

val prepend_conditional_includes :
  conditional_includes:(string * string) List.t -> string -> String.t
(** Prepend each header whose marker [source] mentions and that [source] does not already include.
*)

(** The plain-C defaults of {!C_syntax_config}, the cc backend's, which other backends override. *)
module Pure_C_config (_ : sig
  val procs : Low_level.t array
  val full_printf_support : bool
end) : sig
  (* Written as [sig include ... end] rather than a bare [C_syntax_config] so the compiled [.cmi]
     expands the signature inline and [Emitter_frontier] keeps attributing the inherited renderers
     to [Ir.C_syntax.Pure_C_config]. *)
  include C_syntax_config
end

(** The C-family renderer for one backend's config: routine naming, prelude assembly, kernel
    emission. *)
module C_syntax (_ : C_syntax_config) : sig
  val kernel_ident : String.t -> String.t
  (** The C identifier a routine's kernel is emitted under: sanitized and clear of reserved names.
  *)

  val routine_name_probe :
    prelude:string -> compile:(string -> (unit, string) Result.t) -> routine_name_probe
  (** This dialect's half of a {!type-routine_name_probe}; the backend supplies prelude and
      compiler. *)

  type render_ctx
  (** One routine's rendering state. *)

  val filter_and_prepend_builtins :
    ?conditional_includes:(string * string) List.t ->
    routine_names:String.t List.t ->
    includes:string ->
    builtins:(String.t * string * String.t List.t) List.t ->
    proc_doc:PPrint.ToBuffer.document ->
    unit ->
    String.t
  (** Kernel source: [includes], the builtin definitions the kernels use, then [proc_doc]'s kernels.
  *)

  val doc_to_string : PPrint.ToBuffer.document -> string
  (** Render a document compactly to a string. *)

  val vec_acc_fma :
    prec:Ops.prec -> lanes:int -> dst:string -> a:string -> b:string -> PPrint.document
  (** Render [dst = fma(a, b, dst)] over [lanes]-lane vectors, rounding once as the scalar path
      does. *)

  val compile_main : render_ctx -> Low_level.t -> PPrint.document
  (** Render a statement under the given rendering context. *)

  val create_render_ctx : name:string -> Low_level.sealed_routine -> render_ctx
  (** A fresh rendering context for routine [name], from its optimized lowering. *)

  val zero_out_seen : render_ctx -> int Hash_set.t
  (** The uids whose [Zero_out] has rendered; exposed for [test_render_context]'s white-box checks.
  *)

  val peel_census_enabled : render_ctx -> bool ref
  (** The context's peel-census switch; exposed for [test_render_context]'s white-box checks. *)

  val shared_total_elems : pipelined:Low_level.pipelined_tile Map.M(Tnode).t -> Tnode.t -> int
  (** Element count of a shared declaration including pipeline copies. Raises {!Utils.User_error} on
      overflow. Exposed for white-box unit checks. *)

  val local_decl_bytes :
    workgroup_shared:Set.M(Tnode).t ->
    pipelined:Low_level.pipelined_tile Map.M(Tnode).t ->
    Tnode.t ->
    int
  (** Byte size of a function-scope declared array on a backend without [shared_decl_prefix]:
      {!Tnode.size_in_bytes_peek}, multiplied by [pt_depth] for a pipelined workgroup-shared tile.
      Raises {!Utils.User_error} naming the node on overflow. Exposed for white-box unit checks. *)

  val heap_locals : ?bytes:(Tnode.t -> int) -> budget:int -> Tnode.t list -> Set.M(Tnode).t
  (** Subset of [Local] arrays spilled to the heap once the smallest-first stack total would exceed
      [budget] or overflow [int] (empty when [heap_local_arrays] is false). Default [bytes] is
      {!Tnode.size_in_bytes_peek}. Exposed for white-box unit checks. *)

  val compile_proc :
    name:String.t ->
    Indexing.static_symbol List.t ->
    Low_level.sealed_routine ->
    (string * Backend_intf.kparam_source) list * PPrint.document * Low_level.launch_dims
  (** Render a kernel definition: its parameters with their sources, the code, its launch geometry.
  *)
end

type 'kparams rendered_batch = {
  entries : ('kparams * string * Low_level.launch_dims) array;
      (** Per kernel, in batch order: its parameters, its emitted name and its launch geometry. *)
  assemble : int list -> string;
      (** The source of one translation unit holding the kernels at these indices, in the given
          order: the includes, the builtins those kernels use and their definitions, conditional
          includes applied. [assemble] of every index in order is the batch source a whole-batch
          compile hands its compiler; [assemble [i]] is kernel [i]'s standalone source, which a
          kernel code cache keys on (gh-ocannl-1314). *)
  assemble_units : int list -> max_units:int -> min_unit_bytes:int -> string list;
      (** gh-ocannl-1603: the same kernels as {!assemble} as several translation units, to be
          compiled concurrently and linked into one library: their units -- a kernel, or an outlined
          kernel's parts and the kernel -- packed by size into at most [max_units] sources of at
          least about [min_unit_bytes] each ([0]: no minimum), each with its own prelude. One unit
          is [[assemble idxs]] exactly. *)
  attribute : 'a. int list -> exn -> Stdlib.Printexc.raw_backtrace -> 'a;
      (** Re-raises a failed compile of [assemble idxs] attributed to a routine's name when the
          report points at one of those kernels' declarations. *)
  key_text : int -> string;
      (** Kernel [i]'s standalone source as a kernel code cache keys it (gh-ocannl-1525): its
          prelude verbatim, its definition without width-dependent wrapping and through
          {!Kernel_code_cache.canonical_kernel} -- the names it owns (symbols, scope locals, its
          nodes' identifiers, the emitter's {!minted_derivations} of them) renamed by first
          occurrence and its segment index dropped, so that an unchanged kernel keys alike whatever
          names the rest of the batch made it take. The backend adds the compiler options and looks
          the code up by the stored symbol. *)
}
(** A batch rendered but not compiled ({!Compile_driver.render_batch}): per-kernel entries, and
    source assemblers over kernel indices. *)

(** Renders and compiles routines for a backend, attributing name-caused compile failures to the
    name. *)
module Compile_driver
    (_ : functor
      (_ : sig
         val procs : Low_level.t array
       end)
      -> C_syntax_config) : sig
  val codegen_capabilities : unit -> Backend_intf.codegen_capabilities
  (** {!val-codegen_capabilities} of the backend's config over no kernels. *)

  val routine_name_probe :
    prelude:string -> compile:(string -> (unit, string) Result.t) -> routine_name_probe
  (** {!C_syntax.routine_name_probe} of the backend's config over no kernels. *)

  type 'kparams rendered = 'kparams rendered_batch = {
    entries : ('kparams * string * Low_level.launch_dims) array;
    assemble : int list -> string;
    assemble_units : int list -> max_units:int -> min_unit_bytes:int -> string list;
    attribute : 'a. int list -> exn -> Stdlib.Printexc.raw_backtrace -> 'a;
    key_text : int -> string;
  }
  (** {!type-rendered_batch}. *)

  val render_batch :
    names:string array ->
    'a Indexing.bindings ->
    Low_level.sealed_routine array ->
    includes:string ->
    builtins:(string * string * string list) list ->
    ?conditional_includes:(string * string) list ->
    unit ->
    (string * Backend_intf.kparam_source) list rendered
  (** Render a batch with one syntax instance over all of it, without compiling. *)

  val compile :
    name:string ->
    'a Indexing.bindings ->
    Low_level.sealed_routine ->
    includes:string ->
    builtins:(string * string * string list) list ->
    ?conditional_includes:(string * string) list ->
    ?compiles_source:bool ->
    compile_source:(name:string -> string -> 'b) ->
    unit ->
    'b * (string * Backend_intf.kparam_source) list * string * Low_level.launch_dims
  (** Render one routine into a source and compile it, attributing name-caused failures to the name:
      the compile's result, its parameters, emitted name and launch geometry. *)

  val compile_batch :
    names:string array ->
    'a Indexing.bindings ->
    Low_level.sealed_routine array ->
    includes:string ->
    builtins:(string * string * string list) list ->
    ?conditional_includes:(string * string) list ->
    ?compiles_source:bool ->
    compile_source:(name:string -> string -> 'b) ->
    unit ->
    'b * ((string * Backend_intf.kparam_source) list * string * Low_level.launch_dims) array
  (** {!val-compile} for a batch, rendered into one source named by the routines' common prefix. *)
end
