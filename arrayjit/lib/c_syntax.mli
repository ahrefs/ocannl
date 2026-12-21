(** OCANNL's C-family code generator, shared by the cc, CUDA, HIP and Metal backends: renders
    lowered routines as C, CUDA, HIP or MSL source through a backend's {!C_syntax_config}, and
    reports per-compile censuses of the renderings it chose. *)

open Base

(** The census types, the dialect vocabulary and {!C_syntax_config}, owned by {!C_syntax_intf}. *)
include module type of struct
  include C_syntax_intf
end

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

val blend_local_a : string
(** The local a [Blend_over_locals] blend binds its first arm to; tests find blends by it. *)

val legality_facts : (module C_syntax_config) -> Backend_intf.legality_facts
(** The stable schedule-legality facts derived from a backend's config (gh-ocannl-1463 §3). *)

val codegen_capabilities : (module C_syntax_config) -> Backend_intf.codegen_capabilities
(** The codegen capabilities a backend's config publishes, derived from its own hooks. *)

val default_binop_syntax :
  Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document
(** The C-family layout of a binop's {!Ops.binop_c_syntax} spelling, shared by every backend. *)

val rng_binop_syntax : backend:string -> call:(String.t -> 'a) -> Ops.prec -> Ops.binop -> 'a
(** Render an RNG binop (the Threefry variants, the uniform lane conversion) as its builtin's call.
*)

val all_precs : Ops.prec List.t
(** Every storage-bearing precision: an alias of {!Ops.storage_precs}. *)

val operand_conditionality_violations :
  ternop_syntax:
    (Ops.prec ->
    Ops.ternop ->
    PPrint.document ->
    PPrint.document ->
    PPrint.document ->
    PPrint.ToBuffer.document) ->
  binop_syntax:
    (Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.ToBuffer.document) ->
  select_blend_syntax:(Ops.prec -> select_blend option) ->
  string List.t
(** Where a backend's operator renderings break the operand-evaluation contract; [[]] when nowhere.
*)

val builtin_idents : ('a * 'b * 'c) List.t -> 'a List.t
(** The names a builtins table defines (its entries' keys), for a backend's [ident_blacklist]. *)

val builtin_definitions :
  (String.t * 'a * String.t List.t) List.t -> keys:String.t List.t -> 'a List.t
(** The definitions [keys] need from a builtins table, dependencies included, in table order. *)

val vec_widen_macro : store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> String.t option
(** The cc builtin widening a 16-bit-storage vector to [lanes] lanes of [prec]; [None] otherwise. *)

val vec_narrow_macro : store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> String.t option
(** The cc builtin narrowing [lanes] lanes of [prec] to 16-bit storage; [None] otherwise. *)

val partial_staging_idents : string * string
(** The [(bits, conv)] locals a register tile's partial bf16/fp16 column is staged through. *)

val log_set_temporary : string
(** The temporary a routine-logging [Set] / [Set_dynamic] copies its stored value into. *)

val log_set_local_temporary : string
(** The temporary a routine-logging [Set_local] copies its assigned value into. *)

val vec_result_temporary : string
(** The vector temporary a [Set_from_vec] computes its lanes into. *)

val derived_name : String.t * String.t -> String.t -> String.t
(** The identifier [prefix ^ base ^ suffix] a derivation template spells from [base]. *)

val mem_alias_derivation : string * string
(** Derivation template of a local array's alias pointer. *)

val heap_local_derivation : string * string
(** Derivation template of the allocation a heap-declared local array points into. *)

val grid_chunk_derivations : (string * string) * (string * string) * (string * string)
(** Derivation templates of a pool-chunked [Grid] loop's chunk index, lower and upper bounds. *)

val lane_reduce_derivations : (string * string) * (string * string)
(** Derivation templates of a lane all-reduce's value and partials. *)

val warp_reduce_derivations : (string * string) * (string * string)
(** Derivation templates of a warp-shuffle reduction's value and partials. *)

val mma_fragment_derivation : string * string
(** Derivation template of an MMA fragment register, applied to its node's uid. *)

val acc_touched_derivation : string * string
(** Derivation template of a guarded localized accumulator's write-back flag, applied to its scope
    id. *)

val minted_derivations : (string * string) list
(** Every derivation template the emitter mints names with, for the kernel code cache's renaming. *)

val vec_widen_rows_macros :
  store_prec:Ops.prec -> prec:Ops.prec -> lanes:int -> (string * string) option
(** The [(pack, row)] cc builtins a register tile's A column widens through; [None]: per-row
    widening. *)

val cpp_keywords : string list
(** The words C++ reserves beyond C's, for the CUDA, HIP and MSL backends' blacklists. *)

val implementation_reserved : String.t -> bool
(** Whether [name] lies in the implementation-reserved namespace: [__x] or [_X]. *)

val system_macro_idents : string list
(** Predefined compiler macros outside the reserved namespace ([linux], [unix], ...). *)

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
(** What [tools/vendor_idents.exe] needs from a backend to harvest its toolchain's file-scope names.
*)

val vector_type_names :
  prefixes:String.t List.t -> scalars:String.t List.t -> widths:Int.t List.t -> String.t List.t
(** Every [<prefix><scalar><width>] spelling: GPU dialects' vector-type names, for name blacklists.
*)

val diagnostic_scopes : String.t -> ([> `Error | `Other | `Unscoped ] * String.t) List.t
(** Each line of a compiler report paired with its diagnostic's severity, or [`Unscoped]. *)

val routine_name_in_diagnostics : routine_names:String.t List.t -> String.t -> String.t option
(** The first of [routine_names] whose declaration a compiler's error report blames, if any. *)

val codegen_bug_claim_prefix : string
(** The opening of the sentence a compile-failure report blames OCANNL's codegen with. *)

val codegen_bug_claim : artifact:String.t -> String.t
(** The one-line codegen-bug sentence, asking for [artifact]. *)

val missing_include : String.t -> bool
(** Whether a failed compile's report says a header could not be opened: a toolchain fault. *)

val attribute_routine_name_failure :
  ?report:string ->
  routine_names:(String.t * String.t) List.t ->
  exn ->
  Stdlib.Printexc.raw_backtrace ->
  'a
(** Re-raise a failed compile, as a [Utils.User_error] naming the routine when its name caused it.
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

val with_compiler_options :
  compiler:String.t ->
  options:string list ->
  enrich:(exn -> suffix:String.t -> exn Option.t) ->
  (unit -> 'a) ->
  'a
(** Run [compile], attaching the compiler's options to an exception [enrich] recognizes. *)

(** The [Blend_over_locals] renderings, shared by the emitter and
    {!operand_conditionality_violations}. *)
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
end

(** Builtin parameter guards: a test seam checking builtin calls pass arguments without narrowing.
*)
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

  val emitted : unit -> int
  (** How many guards the preludes assembled in this process carried: zero where no backend declares
      a dialect, which is how a test sees that its guards were never emitted. *)
end

(** Result-type probes (gh-ocannl-2117): a test seam asserting, at compile time, the type of each
    scalar a kernel renders at a float precision. Scope collapse assumes that where
    {!Low_level.typed_at} holds, the rendered text already has the type a local of its precision is
    declared with ([typ_of_prec]); under {!Result_type_probes.with_probes} every such node of every
    kernel, leaves included, fails the backend's compile unless it does. Not probed: the
    explicit-SIMD lanes, integer compute precisions (whose scopes never collapse), and MMA
    fragments. *)
module Result_type_probes : sig
  type claim = prec:Ops.prec -> Low_level.scalar_t -> bool
  (** Which nodes a probe asserts on: those rendered at [prec] it holds for. *)

  val marker : string
  (** A string every probe's failure message carries, so a test can tell a result-type failure from
      another compile failure. *)

  val with_probes : ?claim:claim -> ?asserted:(Ops.prec -> Ops.prec) -> (unit -> 'a) -> 'a
  (** [with_probes ?claim ?asserted f] runs [f] with every kernel rendered in it probed wherever
      [claim] (default {!Low_level.typed_at}) holds, each probe asserting the type of [asserted]
      applied to the node's precision (default the identity). A test seam: kernels are never probed
      outside it. A test passes another [claim], or an [asserted] naming a type the node does not
      have, to show that a backend's compiler refuses a probe on a type it does not hold. *)

  val emitted : unit -> int
  (** How many probes the kernels rendered in this process carried. *)
end

(** C source tokens for builtin and header selection: comments and literals are not uses. *)
module Source_tokens : sig
  type t

  val scan : string -> t

  val scan_static : string -> t
  (** [scan], remembered per domain by content (a bounded number of texts): for text a caller passes
      unchanged again and again, such as a backend's includes and builtin definitions. *)

  val mentions : t -> string -> bool
  (** Whether the code tokens contain [marker]'s tokens in sequence. *)

  val mentions_indexed : t -> string -> bool
  (** [mentions_indexed t] answers [mentions t] for any marker, after one pass indexing [t]: for
      many markers over one scan. *)

  val joined : t list -> t option
  (** The scan of the parts' texts joined by newlines, from their scans: [None] when a part other
      than the last ends inside a comment or a literal, where the joined text has to be scanned. *)
end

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

  val create_render_ctx : name:string -> Low_level.optimized -> render_ctx
  (** A fresh rendering context for routine [name], from its optimized lowering. *)

  val zero_out_seen : render_ctx -> int Hash_set.t
  (** The uids whose [Zero_out] has rendered; exposed for [test_render_context]'s white-box checks.
  *)

  val peel_census_enabled : render_ctx -> bool ref
  (** The context's peel-census switch; exposed for [test_render_context]'s white-box checks. *)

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
    Low_level.optimized ->
    (string * Backend_intf.kparam_source) list * PPrint.document * Low_level.launch_dims
  (** Render a kernel definition: its parameters with their sources, the code, its launch geometry.
  *)
end

(** Renders and compiles routines for a backend, attributing name-caused compile failures to the
    name. *)
module Compile_driver
    (_ : functor
      (_ : sig
         val procs : Low_level.t array
       end)
      -> C_syntax_config) : sig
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
  (** A batch rendered but not compiled: per-kernel entries, and source assemblers over kernel
      indices. *)

  val render_batch :
    names:string array ->
    'a Indexing.bindings ->
    Low_level.optimized array ->
    includes:string ->
    builtins:(string * string * string list) list ->
    ?conditional_includes:(string * string) list ->
    unit ->
    (string * Backend_intf.kparam_source) list rendered
  (** Render a batch with one syntax instance over all of it, without compiling. *)

  val compile :
    name:string ->
    'a Indexing.bindings ->
    Low_level.optimized ->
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
    Low_level.optimized array ->
    includes:string ->
    builtins:(string * string * string list) list ->
    ?conditional_includes:(string * string) list ->
    ?compiles_source:bool ->
    compile_source:(name:string -> string -> 'b) ->
    unit ->
    'b * ((string * Backend_intf.kparam_source) list * string * Low_level.launch_dims) array
  (** {!val-compile} for a batch, rendered into one source named by the routines' common prefix. *)
end
