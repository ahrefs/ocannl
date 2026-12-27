(** The types the C-family code generator ({!C_syntax}) shares with its backends and with the
    consumers of its compile censuses, stated once: the per-compile census types, the dialect
    vocabulary the backends' hooks speak, and {!C_syntax_config}, the signature a backend supplies.
    Like {!Backend_intf} it has no [.mli]; {!C_syntax} re-exports all of it. *)

open Base

(** {1 Compile censuses}

    What each census records about one compile; the domain-local cells, brackets and summaries
    collecting them are in {!C_syntax}. *)

(** How one [Tile_mma] statement rendered: intrinsics, a register tile, or the scalar fallback. *)
type mma_rendering =
  | Mma_intrinsics
  | Mma_intrinsics_ldmatrix
      (** The intrinsic arms fed by warp-cooperative [ldmatrix] loads over a [Swizzle_b128] staged
          tile (gh-ocannl-481 item 3) instead of per-lane gathers. Recorded distinctly because the
          gh-476 sweep must be able to pin which of the two load paths a timing measured. *)
  | Mma_register_tiled
  | Mma_scalar_fallback
[@@deriving sexp_of, compare, equal]

(** Whether a compiled routine's tensorization request was honoured (gh-ocannl-626). Three states,
    not a boolean, because "this routine has no tensor-core work in it" and "this routine asked for
    tensor-core work and got the scalar fallback" are opposite readings of a timing and the boolean
    that collapses them is the defect: an [Tile_mma]-free routine is not a failure, a wholly
    declined one is. Mixed renderings — some statements honoured, some declined — read as
    {!Tensorized}, and the counts on {!mma_summary} say by how much; the label answers "did any
    tensor-core / SIMD-tile emission happen", the counts answer "how much of what was asked for". *)
type tensorization =
  | Not_requested
      (** Codegen emitted no [Tile_mma] statement at all: nothing about this routine claims tensor
          cores, and a timing of it is not a tensorized timing. *)
  | Tensorized
      (** At least one [Tile_mma] statement rendered to a real tensor-core or SIMD-register-tile
          emission ({!Mma_intrinsics}, {!Mma_intrinsics_ldmatrix}, {!Mma_register_tiled}). The C
          backends' register-tiled rendering counts: it is the SIMD-tile emission those backends
          have, and the point of the label is fallback-vs-not, not which ISA. *)
  | Scalar_fallback
      (** [Tile_mma] statements were emitted and {e every} one of them declined to the lane-0 scalar
          fallback. A timing labeled tensorized in this state measured scalar code. *)
[@@deriving sexp_of, equal]

type emitted_mma = {
  mma_a_prec : Ops.prec;
  mma_b_prec : Ops.prec;
  mma_d_prec : Ops.prec;
  mma_accum_prec : Ops.prec;
  mma_tf32 : bool;
}
[@@deriving sexp_of]
(** Operand storage precisions, actual emitted accumulator precision (from
    {!C_syntax_config.mma_arm}), and active [tf32_matmuls] flag of a [Tile_mma] statement that
    rendered through the backend's intrinsic hook ({!Mma_intrinsics} / {!Mma_intrinsics_ldmatrix};
    gh-ocannl-1092). Never recorded for {!Mma_scalar_fallback} or {!Mma_register_tiled}. *)

type mma_summary = {
  renderings : (string * mma_rendering) list;
      (** The census entries of one compile, in emission order (kernel name, rendering). Fissioned
          segments of one routine contribute their kernels to the same summary. *)
  tensorization : tensorization;
  statements : int;  (** [Tile_mma] statements emitted: [List.length renderings]. *)
  scalar_fallbacks : int;  (** Of those, how many rendered as the lane-0 scalar fallback. *)
  fragment_scopes : int;
      (** gh-ocannl-1707: persistent-fragment regions ([Low_level.fragment_region]) the backend's
          fragment hook rendered, the accumulator register-resident across the whole reduction. Not
          counted: a region whose hook declined (its [Tile_mma]s alias the target per statement, or
          fall back), and a pad-masked contraction's fragment, which is never marked as one. *)
  emitted_formats : emitted_mma list;
      (** gh-ocannl-1092: storage precision triples and [tf32_matmuls] setting of the intrinsic
          [Tile_mma] statements that actually emitted during this compile, in emission order. *)
}
[@@deriving sexp_of]
(** What a compile's {!Ir.C_syntax.mma_census} says about the routine it produced (gh-ocannl-626).
    Derived once, where the routine is compiled, so that "did this tensorize" is a property of the
    compiled routine rather than of whichever call site remembered to bracket the global. *)

(** Why a site's width decision declined a base the peel reached: {!Low_level.accum_skip}, the
    shared decision's own reasons (gh-ocannl-1151), re-exported for the census. *)
type peel_skip = Low_level.accum_skip = Skip_debug_logging | Skip_dead_level | Skip_accum_pinned
[@@deriving sexp_of, equal, compare]

type peel_verdict = {
  levels : int;
      (** Loop levels the localized scope spans: the level being rendered, plus those
          {!Low_level.peel_accum_nest} took below it. One for a reduction localized at its own
          level; two where the accumulated cell let the peel swallow the enclosing level too. *)
  guards : Low_level.peel_guard_verdict list;
      (** The verdict of each [If] among them, outermost first. *)
}
[@@deriving sexp_of, equal, compare]
(** What a localizing site DECIDED (gh-ocannl-733). A named record rather than an inline one so a
    consumer can hold one: comparing the verdicts of two compiles is the whole use. *)

(** One reduction site's peel outcome: localized, ceded to a wide rendering, refused, or not
    attempted. *)
type peel_site =
  | Peel_localized of peel_verdict  (** The site localized, deciding this. *)
  | Peel_ceded of peel_verdict
      (** The width decision reached a base the serial rendering would have localized, deciding this
          — and the site rendered a form that holds the accumulator at that same residency somewhere
          other than a minted scope: the warp-shuffle tree or the SIMD accumulator grid
          (gh-ocannl-754). Not {!Peel_localized}, since no scope was minted; not a skip, since the
          width question was asked and answered wide. A test can therefore pin that the shuffle or
          the grid took its width from the one shared decision rather than from a recognizer of its
          own. *)
  | Peel_refused of Low_level.peel_refusal  (** [Low_level.peel_accum_nest] refused, with why. *)
  | Peel_not_attempted of peel_skip
      (** The peel reached a base, and localization was not attempted, for this reason. Every
          rendering of the level then keeps the accumulator at storage width (gh-ocannl-754). *)
[@@deriving sexp_of, equal, compare]

type peel_summary = {
  sites : (string * peel_site) list;
      (** The census entries of one compile, in emission order (kernel name, site). Fissioned
          segments of one routine contribute their kernels to the same summary. *)
  localized : int;
  ceded : int;
      (** Sites whose width decision was wide and whose rendering held the accumulator outside a
          scope (gh-ocannl-754). *)
  declined : int;  (** Sites that did not localize or cede, refused and not-attempted together. *)
}
[@@deriving sexp_of]
(** What a compile's {!Ir.C_syntax.peel_census} says about the routine it produced (gh-ocannl-733).
*)

(** Which codegen arm rendered one [For_loop] level (gh-ocannl-724). *)
type loop_rendering =
  | Render_serial
      (** Plain serial [for] loop: [Serial], an unbound hardware axis, a declined [Vectorized]
          accumulation or pragma-less [Vectorized] fallback, or a declined lane all-reduce. *)
  | Render_vectorize_pragma
      (** Serial [for] loop prefixed with {!C_syntax_config.vectorize_pragma} (a non-accumulating
          [Vectorized] fallback). *)
  | Render_localized_peel
      (** [try_localize_serial_reduce] wrapped the level in a minted [Local_scope]; the peeled
          levels re-render inside that scope and record their own arms with [in_peel_scope = true].
      *)
  | Render_unrolled of { copies : int }
      (** [Unrolled] loop emitted as [copies] repeated index-bound blocks. *)
  | Render_simd_reduce of { target : [ `Cell | `Local ]; lanes : int; chains : int }
      (** [try_vectorize_reduce]: explicit SIMD accumulator grid folding into a memory cell or an
          enclosing scope local. *)
  | Render_simd_elementwise of { lanes : int }
      (** [try_vectorize]: explicit SIMD elementwise loop. *)
  | Render_warp_shuffle of { warps : int }
      (** [try_warp_reduce]: [Workgroup_reduce] warp-shuffle tree over [warps] warps. *)
  | Render_lane_all_reduce of { warps : int }
      (** [try_lane_all_reduce]: [Workgroup_reduce] butterfly / cross-simdgroup all-reduce into a
          scope local. *)
  | Render_hardware_binding of [ `Grid | `Workgroup ]
      (** [hardware_binding]: bound to a hardware grid or workgroup register. *)
  | Render_parallel_grid of { chunks : int }
      (** [parallel_grid_loop]: CPU thread-pool chunked [Grid] loop. *)
[@@deriving sexp_of, equal]

type loop_render_entry = {
  kernel : string;
  axis : Low_level.axis_type;
  in_peel_scope : bool;
      (** [true] when this level was re-rendered inside a scope minted by {!Render_localized_peel}.
      *)
  rendering : loop_rendering;
}
[@@deriving sexp_of, equal]
(** One rendered [For_loop] level in the per-level rendering census. *)

(** How one emitted memory store to a tensor node rendered (gh-ocannl-724). *)
type store_rendering =
  | Store_from_scope of {
      mint : Low_level.scope_mint;
      peeled : bool;
          (** [true] when [try_localize_serial_reduce] minted or hoisted this closing scope; [false]
              when the [Local_scope] was already in the IR (virtualization or a schedule mint). *)
      reads_target : int;
          (** Direct [Get]/[Get_dynamic] reads of the written node inside the scope body (1 for an
              opening load of an accumulated cell, 0 for an owned or zero-seeded accumulator). *)
      has_where_update : bool;
          (** Whether any [Set_local] to this scope's local inside the body updates through
              {!Ops.Where}. *)
    }
  | Store_simd_epilogue
      (** Closing fold of a cell-targeted {!Render_simd_reduce} grid into the target cell. *)
  | Store_warp_epilogue
      (** Closing lane-0 fold of a {!Render_warp_shuffle} tree into the target cell. *)
  | Store_mma
      (** Non-fallback {!Low_level.Tile_mma} tile store (register-tiled, hardware MMA intrinsic, or
          persistent MMA fragment-scope closing store). *)
  | Store_rmw of { reads_target : int }
      (** Direct read-modify-write store ([Set], [Set_dynamic], [Set_from_vec], or packed
          [try_vectorize] store): RHS is not a closing [Local_scope] and evaluates
          [reads_target >= 1] reads of the written node. *)
  | Store_plain
      (** Plain store ([Set], [Set_dynamic], [Set_from_vec], packed [try_vectorize] store, or
          expanded [Zero_out]) that neither closes a [Local_scope] nor reads the written node. *)
[@@deriving sexp_of, equal]

type store_render_entry = {
  kernel : string;
  tn_uid : int;
  rendering : store_rendering;
  reads : (int * int) list;
      (** Per-UID read counts (sorted by UID) of tensor nodes evaluated by this store (respecting
          {!Ops.val-binop_conditionality} and {!Ops.val-ternop_conditionality}; includes the dynamic
          index expression for [Set_dynamic]). *)
}
[@@deriving sexp_of, equal]
(** One emitted memory store in the per-level rendering census, keyed by the node's {!Tnode.t.uid}.
*)

type render_summary = {
  loops : loop_render_entry list;
      (** Every [For_loop] rendered during this compile, in pre-order emission order. *)
  stores : store_render_entry list;
      (** Every tensor write ([Set], [Set_dynamic], [Set_from_vec], packed [try_vectorize] stores,
          SIMD-reduce cell epilogue, warp-shuffle epilogue, non-fallback [Tile_mma] store) emitted
          during this compile, in emission order. *)
}
[@@deriving sexp_of, equal]
(** What a compile's per-level rendering census says about the routine it produced. *)

(** One serial accumulation's volatility-census entry, by the emitted identifier. *)
type volatility_site =
  | Volatile_accumulation_reads of string
      (** A reduction-shaped scope local for which the backend selected expression-level [volatile]
          pointer casts on any device reads in its accumulating loop, by the local's emitted
          identifier: the localized accumulation form (gh-ocannl-731, gh-ocannl-820). *)
  | Plain_accumulator of string
      (** A reduction-shaped scope local whose reads stay plain — either this backend does not
          request the workaround, or no materialized device read was emitted in its accumulating
          loop. The accumulator itself stays register-resident in both cases. *)
  | Volatile_rmw_reads of string
      (** A device-memory read-modify-write ([Set] at an address invariant across an enclosing
          serial loop, or [Set_dynamic] whose static axes are invariant across an enclosing serial
          loop), whose device reads use expression-level [volatile] pointer casts. *)
[@@deriving sexp_of, equal]

type volatility_summary = {
  entries : (string * volatility_site) list;
      (** The census entries of one compile, in emission order (kernel name, site). Fissioned
          segments of one routine contribute their kernels to the same summary. *)
  requested : bool;
      (** Whether the backend this compile ran on asks for the workaround
          ({!C_syntax_config.volatile_serial_accumulation}). [false] makes every localized site a
          {!Plain_accumulator} and suppresses the device-memory RMW arm entirely. *)
  volatile_accumulations : int;
  plain_accumulations : int;
  volatile_rmw_reads : int;
}
[@@deriving sexp_of]
(** What a compile's volatility census says about the routine it produced (gh-ocannl-782). *)

(** Why an outermost [Grid] loop rendered serially on a pool-backed backend. *)
type grid_serial_reason =
  | Grid_opaque_body  (** An opaque statement or a barrier sits under the loop body. *)
  | Grid_scope_local_escapes
      (** A scope local is set under the loop but declared outside it, so its function-scope storage
          would race across chunks. *)
  | Grid_local_accessed_outside of string
      (** This local is written grid-variantly (it fails the shared rule) and is also accessed
          outside the outermost [Grid] loops binding this symbol (it fails the privatization rule).
      *)
  | Grid_local_not_covering of string
      (** This local fails the shared rule, and its first access per iteration is not a standalone
          covering write (it fails the privatization rule). *)
  | Grid_private_over_cap of { private_bytes : int; cap : int }
      (** Every local the loop needs privatized could be, but their combined per-chunk footprint
          exceeds [cap], the resolved [cc_grid_private_bytes_cap]. The reported [private_bytes]
          saturates at [Int.max_value] on overflow ({!Ir.C_syntax.per_chunk_private_bytes_cap}). *)
  | Grid_below_min_updates of { updates : int; floor : int }
      (** The launch's estimated scalar updates ({!Ir.C_syntax.grid_update_count}, saturating at
          [floor]) fall below [floor], the resolved [cc_grid_min_updates] (for a multi-occurrence
          symbol group, every multi-trip occurrence in the group fell below [floor]). *)
  | Grid_offset_range of { from_ : int; to_ : int }
      (** The loop does not start at 0, which the chunked rendering assumes. *)
[@@deriving sexp_of, equal]

(** One outermost [Grid] loop's decision: rendered on the pool, or serial and why. *)
type grid_site =
  | Grid_pool of { private_bytes : int }
      (** Rendered on the pool, each chunk privatizing [private_bytes] of tiles (0 when none). *)
  | Grid_serial of grid_serial_reason
[@@deriving sexp_of, equal]

type grid_entry = { kernel : string; loop : string; site : grid_site } [@@deriving sexp_of]
(** One outermost [Grid] loop: the kernel it is in, its loop index's identifier, the decision. *)

type grid_summary = {
  loops : grid_entry list;
      (** The census entries of one compile, in emission order. Fissioned segments of one routine
          contribute their kernels to the same summary. *)
  pool : bool;
      (** Whether any kernel of this compile was rendered with pool-parallel [Grid] loops available
          at all: a pool-backed backend ([cc_parallel_grid] not [none]) with more than one chunk and
          no [debug_log_from_routines]. [false] means no entry was recorded, and on a GPU backend
          that a [Grid] loop is a hardware grid, not a serial loop. *)
  pool_rendered : int;
  serial : int;
}
[@@deriving sexp_of]
(** What a compile's Grid census says about the routine it produced (gh-ocannl-1668). *)

type compile_census = {
  mma : mma_summary;
  peel : peel_summary;
  render : render_summary;
  volatility : volatility_summary;
  grid : grid_summary;
}
[@@deriving sexp_of]
(** All five codegen censuses of one compile, collected together by
    {!Ir.C_syntax.with_compile_census}. *)

(** {1 Dialect vocabulary}

    The values the backends' hooks in {!C_syntax_config} exchange with the renderer. *)

type mma_space = [ `Device | `Shared | `Thread | `Fragment of string ]
(** The address space of a tile-MMA operand as the emission hooks see it. *)

type mma_layout = [ `Plain | `Swizzled_b128 ]
(** The physical layout of a tile-MMA operand's storage (gh-ocannl-481 item 3, D2). This is the
    whole [Stage] -> emission contract: the emission never re-derives the layout, it trusts the
    component it is handed.

    [`Swizzled_elem] operands never reach a hook — the [Tile_mma] rendering declines them centrally,
    since no intrinsic load form matches an element-granularity permutation. [`Swizzled_b128] is
    only passed when the access is reconstructible from [(ptr, ld)] alone: the pointer is the tile
    origin of a rank-2 node whose minor dim is [ld], so the element at [(row, col)] sits at
    [row*ld + (((col/u) lxor (row land (ld/u - 1))) * u)] with [u = 16 / prec_in_bytes] — everything
    else declines. *)

type mma_operand = PPrint.document * int * mma_space * mma_layout
(** A tile-MMA operand: tile-base pointer, leading-dimension stride, address space, layout. *)

type mma_source = int * mma_space * mma_layout
(** A tile-MMA input operand described but not addressed: leading-dimension stride in elements,
    address space, physical layout — no pointer. This is how the a and b operands reach both
    emission hooks, because a caller does not always have an address to give: a software-pipelined
    tile's live copy rotates per k-block (gh-ocannl-487), so its pointer only exists inside the
    rotor loop, and {!C_syntax_config.mma_fragment_syntax} runs outside it.

    Everything an arm decides acceptance by is here — the pointer never was a criterion. *)

type mma_emission = a_ptr:PPrint.document -> b_ptr:PPrint.document -> PPrint.document
(** The emitting half of an accepted {!C_syntax_config.mma_syntax} call: the arm has committed, and
    only the a/b tile addresses are still outstanding. Splitting the hook this way makes
    [Option.is_some (mma_syntax ...)] a support predicate usable wherever a call is known but not
    yet addressed — with no separate acceptance implementation that could drift from the emitting
    one. *)

type async_copy_syntax = {
  ac_copy : dst:PPrint.document -> src:PPrint.document -> bytes:int -> PPrint.document;
      (** One element-sized asynchronous global→workgroup-shared copy statement; [dst] and [src] are
          element addresses ([&ident[offset]]) and [bytes] the element size — 4 or 8 today. The
          hardware also copies 16, but a 16-byte copy requires a 16-byte-aligned destination, and
          plain workgroup-shared declarations align to the element type only (4 for [uint4x32_t]) —
          so 16 stays out of the per-element eligibility until a rendering guarantees the alignment
          (Codex P2 on PR #317). The copy is byte-for-byte: eligibility (same storage precision on
          both sides, no value transformation) is the caller's check. *)
  ac_wait_all : string;
      (** Statement completing every asynchronous copy issued so far by the calling thread,
          committed or not (CUDA [cp.async.wait_all]). Cross-thread visibility still needs the
          workgroup barrier the caller emits right after. *)
}
(** gh-ocannl-487 phase 2: asynchronous staging copies for software-pipelined tiles (see
    {!C_syntax_config.async_copy}). *)

type blend_wrapper = [ `Lambda | `Stmt_expr ]
(** Wrapper around {!Blend_over_locals}'s local bindings: an immediately-invoked C++ lambda
    (CUDA/HIP, where NVRTC rejects statement expressions) or a GNU statement expression (MSL 3.1,
    where lambdas are unsupported). *)

(** How a backend renders a value select both of whose arms it may evaluate (gh-ocannl-1622,
    gh-ocannl-1695): {!C_syntax_config.select_blend_syntax}'s answer.

    - [Blend_truth blend]: [blend truth a b], applied to the select's C truth expression -- built by
      [C_syntax.pp_scalar_op] as the C spelling's own test -- and the two arms (cc, whose
      [OCANNL_SELECT] final step needs the truth apart from the arms);
    - [Blend_over_locals { decl; wrap }]: the backend's own short-circuiting spelling
      ([ternop_syntax] / [binop_syntax]) applied to arms first bound to locals declared [decl]
      (C++'s [auto]) inside [wrap]. The truth is exactly the dialect's own test, and each local
      keeps its arm's type, so the value and type are the short-circuiting spelling's. [`Lambda] is
      an immediately-invoked lambda (CUDA/HIP: NVRTC 13.4 rejects [({ ... })]); [`Stmt_expr] is a
      GNU statement expression [({ decl ocannl_sel_a__ = ...; ...; })] (MSL 3.1 rejects C++ lambdas,
      gh-ocannl-2400). *)
type select_blend =
  | Blend_truth of (PPrint.document -> PPrint.document -> PPrint.document -> PPrint.document)
  | Blend_over_locals of { decl : string; wrap : blend_wrapper }

(** How a dialect spells a builtin's parameter guard ({!Ir.C_syntax.Param_guards}): [C_guards] a
    compile-time assertion over the operand's [__typeof__] (GNU C), [Cxx_guards] a braced
    initialization, which C++ (and so MSL) rejects when it narrows, with an additional refusal of
    class operands converting by value into integer parameters. *)
type param_guard_dialect = C_guards | Cxx_guards

(** How a dialect spells a result-type probe ({!Ir.C_syntax.Result_type_probes}): [C_probes] a
    statement expression asserting over its local's [__typeof__] (GNU C), [Cxx_probes qualifier] a
    function template whose parameter type is deduced from its argument, declared with [qualifier]
    ([inline] on Metal, [__device__ __forceinline__] on CUDA and HIP). *)
type result_probe_dialect = C_probes | Cxx_probes of string

type private_array_cell = { cell_type : string; load_cell : string; store_cell : string }
(** The physical cell type and its load and store functions for a thread-private array. *)

(** How a backend's kernels deliver routine-log messages when [debug_log_from_routines] is on: the
    kernel parameter (if any), whether the kernel opens/flushes/closes a [FILE*], and the emitted
    logging call are coupled facts of one channel. *)
type log_channel =
  | Log_file of { param_typ : string; param_name : string }
      (** Host-side C backends (cc, multidev_cc): the kernel receives a file-path parameter (e.g.
          [const char* log_file_name]), opens/flushes/closes [FILE* log_file], and logs with
          [if (param_name && log_file) fprintf(log_file, ...);]. *)
  | Log_id of { param_typ : string; param_name : string }
      (** Device-side [printf] backends (CUDA, HIP): the kernel receives an integer identifier
          parameter (e.g. [int log_id]) and logs with [printf("<prefix>%d: ...", param_name, ...);].
      *)
  | Log_os of { object_name : string }
      (** Metal OS log: no kernel parameter and no file management; logs with
          [<object_name>.log_debug(...);] (e.g. [os_log_default]). *)

(** {1 The backend configuration signature} *)

(** What a backend supplies to the C-family renderer: the procedures it renders, and its dialect's
    spellings, capabilities and hooks, grouped into the signature-local parts it includes. The parts
    are not exported: a backend implements them flat, as one structure. *)
module type C_syntax_config = sig
  val procs : Low_level.t array
  (** The low-level procedures this functor application will render: one per kernel of the
      compilation unit (a singleton for a plain compile, one entry per routine for a batch). The
      functor reads them for whole-unit analyses -- the identifier census, the scope-local verdicts
      -- while each kernel's own rendering goes through {!Ir.C_syntax.C_syntax.compile_proc}, which
      takes the full {!Low_level.optimized} record. *)

  (** How the dialect spells a kernel's declarations: names, parameter lists, element types and
      literals. *)
  module type Naming := sig
    val main_kernel_prefix : string
    val buffer_prefix : string
    val buffer_suffix : pos:int -> string
    val arg_int_prefix : string
    val loop_index_type : string
    val extra_args : string list
    val typ_of_prec : Ops.prec -> string

    val constant_literal : Ops.prec -> float -> string
    (** The token for a [Constant] at the given evaluation precision. The renderer still wraps it
        with [convert_precision ~from:Ops.double ~to_:prec]. The default ignores [prec] and uses
        [c_float_literal]; a dialect may override it to avoid parsing an integer target through a
        floating-point type. *)

    val supports_f64 : bool
    (** Whether [typ_of_prec] accepts f64 tensor storage. Explicit so capability queries need not
        deliberately raise through a rendering function. *)

    val vec_typ_of_prec : length:int -> Ops.prec -> string
    val ident_blacklist : string list

    val vendor_routine_idents : string list
    (** File-scope names the backend's own vendor headers declare (or its compiler predefines) that
        a kernel DEFINITION cannot take, beyond the C floor [c_stdlib_idents] already covers: global
        type names, macros, dialect keywords, and C-linkage functions (gh-ocannl-707). Constrains
        routine names only ({!Ir.C_syntax.C_syntax.kernel_ident}), for the reason [c_stdlib_idents]
        does: a parameter or a local may shadow these, a file-scope definition may not. Names in the
        implementation's reserved namespace ([__x], [_X]) need no entry:
        {!Ir.C_syntax.implementation_reserved} closes that class by rule. [[]] for a dialect whose
        headers stop at the C floor. *)

    val node_ident_prefix : string
    (** Prepended to every identifier a tensor node takes in an emitted kernel -- a parameter, a
        pool-pointer local, a kernel-scope or shared array -- and to nothing else: not to the node's
        code name ({!Tnode.t.code_name}, what debug output and error messages show), not to the text
        of a routine log line, not to scope locals ([v<scope>_<name>] already carries a prefix)
        (gh-ocannl-1338).

        A GPU dialect's vendor headers declare global types ([float4], [uint4], [half2]) and macros
        ([M_PI_F], [MAXFLOAT], [CUDARTAPI]) outside the reserved namespace, and the kernel body
        spells the types: a parameter named [uint4] shadows the type for every later [device uint4*]
        of the kernel, and a node named after a macro is macro-expanded before it is declared. A
        fixed prefix closes that class by construction, where a blacklist would have to track every
        header the toolchain's runtime compiler pulls in, including built-in ones no file holds.
        [""] for cc, whose only headers are the C library's: their macros and the types the renderer
        spells are already in [ident_blacklist], and the compiler's predefined macros are closed by
        rule ({!Ir.C_syntax.implementation_reserved}, {!Ir.C_syntax.system_macro_idents}). *)

    val ptr_param_style : [ `Per_param | `Pooled of int ]
    (** How materialized in-context tensor nodes are passed to the kernel. [`Per_param] (the
        default, used by C and CUDA) emits one typed pointer parameter per node, whose host side
        binds [pool_base + offset] -- byte-identical to the pre-pooling codegen. [`Pooled n] (Metal)
        emits a fixed [n] byte-pointer pool parameters plus one (pool_index, byte_offset) slot
        table, and a kernel prologue that forms each node's typed pointer by casting (pools at
        slot.pool) + offset. This collapses O(num_nodes) buffer bindings to [n] + 1, which Metal
        needs to stay under its ~31 argument-buffer binding limit. *)

    val restrict_keyword : string
    (** No-alias qualifier for kernel pointer parameters and, in the pooled style, for the derived
        per-node pointers ([restrict] / [__restrict__] / [__restrict]). Sound because kernel
        parameters are buffer-owning roots addressing disjoint (sub-)ranges: alias views are
        rewritten to parent accesses at assignments lowering and never reach [compile_proc]'s
        parameter list (asserted there; gh-ocannl-164). The merge buffer stays unqualified — a
        streaming merge mode could point it at a live same-device buffer. *)
  end

  include Naming

  (** How the dialect spells scalar and vector operators, precision conversions and selects, and the
      dialect of the guards and probes the test seams wrap around them. *)
  module type Operators := sig
    val ternop_syntax :
      Ops.prec ->
      Ops.ternop ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document ->
      PPrint.document

    val binop_syntax :
      Ops.prec -> Ops.binop -> PPrint.document -> PPrint.document -> PPrint.document
    (** The dialect's underlying binary operator spelling. For truth operators ({!Ops.Truth} under
        {!Ops.binop_integer_valuation}: comparisons and logical connectives),
        {!Ir.C_syntax.C_syntax} wraps the result with {!truth_conversion} before any consumer sees
        it. *)

    val truth_conversion : Ops.prec -> string * string
    (** [(prefix, suffix)] converting a dialect's C/C++ truth result ({!Ops.Truth} binary operators:
        [Cmplt], [Cmple], [Cmpeq], [Cmpne], [And], [Or]) at this compute precision to a value of
        [prec] wherever overloaded consumers would otherwise reject or mis-resolve the raw [bool]
        expression; [("", "")] (the {!Ir.C_syntax.Pure_C_config} default) leaves [binop_syntax]'s
        result unchanged (gh-ocannl-2891).

        Applied centrally by {!Ir.C_syntax.C_syntax} around [binop_syntax]'s output via
        [C_syntax.wrap_conversion], so the wrapper must not introduce short-circuiting constructs
        ([?], [&&], [||]) and must return [("", "")] rather than raising on precisions where
        [binop_syntax] succeeds (e.g., Metal's unsupported [Double_prec]). *)

    val builtin_param_guards : param_guard_dialect option
    (** The dialect of the builtin parameter guards a kernel's prelude carries under the test seam
        {!Ir.C_syntax.Param_guards.with_guards} (gh-ocannl-1768); [None] (the
        {!Ir.C_syntax.Pure_C_config} default) guards nothing. *)

    val result_type_probes : result_probe_dialect
    (** The dialect of the result-type probes a kernel carries under the test seam
        {!Ir.C_syntax.Result_type_probes.with_probes} (gh-ocannl-2117);
        {!Ir.C_syntax.Pure_C_config}'s default is [C_probes], so a C++ dialect must say so. *)

    val select_blend_policy : unit -> Device_description.select_blend_policy
    (** The effective backend policy for speculating value select arms. *)

    val select_blend_syntax : Ops.prec -> select_blend option
    (** A branchless rendering of a value select at this compute precision (gh-ocannl-1622), in one
        of the {!Ir.C_syntax_intf.select_blend} forms: it must evaluate both arms unconditionally —
        each rendered before any [?:], [&&] or [||]
        ({!Ir.C_syntax.operand_conditionality_violations} checks it) — and have exactly the C type
        and value of the short-circuiting spelling it replaces, bit for bit. [pp_scalar_op] uses it
        for a [Where], [Relu_gate] or [Satur01_gate] that the policy and
        {!Low_level.speculable_select} admit, keeping the condition exactly as the short-circuiting
        spelling tests it.

        Why: C forbids evaluating the unselected arm of [?:], so where an arm holds a load the
        compiler cannot prove dereferenceable it emits a conditional branch, and a step's time
        follows the data (cifar_resnet's inlined ReLU and max-pool backward selects on cc,
        gh-ocannl-1557). With both arms already values, the compiler if-converts. HIP blends
        load-free arms over [auto] locals and leaves selected loads behind their condition
        (gh-ocannl-2427). [None] (the {!Ir.C_syntax.Pure_C_config} default) keeps the
        short-circuiting [ternop_syntax] / [binop_syntax] spelling: CUDA's, which ptxas if-converts
        itself. Metal blends speculable selects inside single-threaded serial-loop kernels via a GNU
        statement expression and keeps parallel GPU kernels short-circuiting (gh-ocannl-2400). *)

    val unop_syntax : Ops.prec -> Ops.unop -> PPrint.document -> PPrint.document
    val vec_unop_syntax : Ops.prec -> Ops.vec_unop -> PPrint.document -> PPrint.document
    val convert_precision : from:Ops.prec -> to_:Ops.prec -> string * string

    val condition_decodes_to_single : Ops.prec -> bool
    (** Whether a scalar condition at this compute precision cannot be tested directly in the
        dialect's truth contexts ([?:], [if], [!]) and must first be decoded to {!Ops.single} via
        {!convert_precision}: e.g., cc's software-encoded narrow floats (where [-0.0] is a non-zero
        bit pattern) and CUDA/HIP's fp8 struct (ambiguous implicit conversions to [bool]).
        {!Ir.C_syntax.Pure_C_config} defaults to [false] (gh-ocannl-2868). *)
  end

  include Operators

  (** What values a kernel's arithmetic produces: the precisions it computes and accumulates at, and
      what the dialect's compiler may do to it. *)
  module type Numerics_policy := sig
    val compute_prec : Ops.prec -> Ops.prec
    (** The precision the {e arithmetic} over a node runs at, given the precision the node is
        {e stored} at (gh-ocannl-517). Identity by default: a backend with native arithmetic at
        every storage width computes where it stores, which is what the GPU backends do
        ([__nv_bfloat16], MSL's [bfloat]/[half], and the 16-bit tensor-core shapes that consume
        them).

        The CPU backends have no 16-bit arithmetic, so they map the narrow floats to f32 (subject to
        {!Ir.Numerics.narrow_compute_f32}). Reads then widen once at the load and the result narrows
        once at the store, instead of every operator round-tripping through f32 and rounding its
        result to the narrow format — the "16-bit storage, f32 compute" of gh-ocannl-517.

        Only the register precision of an assignment's intermediates is at stake: this function is
        never consulted for a declaration, a kernel parameter, or a buffer's element type, which
        always take the storage precision. A cast is not an intermediate: [Round_read] renders at
        the precision it rounds to, and a scope still holding a {!Ir.Low_level.narrowing_read} stays
        at its storage precision (gh-ocannl-1866). It must be a function of the storage precision
        alone — identical across sibling autotune candidates — or schedule transforms would stop
        being numerics-preserving. *)

    val accum_prec : Ops.prec -> Ops.prec
    (** The precision a reduction {e accumulator} resides at across its whole nest, given the
        precision the accumulated node is stored at (gh-ocannl-663). Where it differs from the
        storage precision, every serial-rendered form of a recognized accumulation — the plain
        serial fallback, unrolled and partitioned nests, and reduction-shaped scope locals — holds
        the accumulator here and narrows once at the store, so a reduction's effective accumulation
        width is a per-backend policy, never a property of which schedule or rendering ran
        (gh-ocannl-639's guarantee, extended beyond [compute_prec]).

        On the CPU backends this {e is} [compute_prec]: the accumulator is an assignment
        intermediate like any other. The GPU backends compute where they store ([compute_prec] is
        the identity on their native narrow arithmetic) but accumulate per their tensor-unit format
        triples, and this hook is where a backend mirrors those: CUDA's bf16 mma legs hold f32
        per-lane registers across the whole [k] extent (the hardware has no bf16 accumulate), so its
        serial legs must widen bf16 the same way. HIP and Metal keep bf16 residency only under
        [Numerics.Bf16_narrow]: under the default [Bf16_auto] each swaps its uniform-bf16 arm to an
        f32 accumulator fragment and widens its serial legs to match (gh-ocannl-1051, gh-ocannl-2029
        — Metal's bf16 fragment narrows per 8-deep k block, never per step like a narrow serial
        loop). fp8 has an accumulator format on no backend and follows the CPU policy (f32)
        everywhere; f16 accumulates natively at f16 in every seeded GPU triple and stays put.

        The recognized accumulation update renders {e wholly} at this precision, contribution
        included — gh-ocannl-639's rendering shape, kept on GPU deliberately: operand widenings are
        exact, a narrow-by-narrow product is exact at the wider precision (the same
        full-precision-product semantics the tensor units apply per element), and the FMA form stays
        a single fused operation. Statements outside recognized accumulations keep {!compute_prec}.

        Must resolve at least as wide as {!compute_prec} (asserted at codegen setup: narrowing an
        intermediate below its own arithmetic precision would round-trip every update), and like it
        must be a function of the storage precision alone. When overriding {!compute_prec}, override
        this together with it — the two are bound at [include] time, so a stale pairing does not
        track the override. *)

    val vector_prec_ok : Ops.prec -> bool
    (** Whether the explicit vector-arithmetic renderings ([`Vec_extensions] [Vectorized] loops and
        reductions) can operate at this {e compute} precision. f32 and f64 everywhere; fp16
        additionally on CPU targets with native 16-bit arithmetic (gh-ocannl-516), which is exactly
        where {!compute_prec} leaves [Half_prec] alone. A storage precision this rejects can still
        be vectorized when {!compute_prec} maps it to one this accepts -- that is gh-ocannl-517's
        convert-on-load/store. The [`Packed_struct] rendering does no vector arithmetic and does not
        consult this: its own gate admits every float precision with a full-width [vec_typ_of_prec]
        pack type that is also the storage precision of the nodes it packs (gh-ocannl-1295). *)

    val compiler_contraction_off : unit -> bool
    (** Whether this backend's kernel compile is pinned so its compiler never contracts a
        [a * b + c] into a fused multiply-add on its own (gh-ocannl-1457), derived from the same
        option or header builder the compile uses: cc's [cc_backend_fp_contract=off]
        ([-ffp-contract=off], placed after any [-ffast-math]), CUDA's [--fmad=false]
        ([cuda_fast_math=false]), HIP's [-ffp-contract=off] ([hip_fast_math=false]), and Metal's
        [#pragma STDC FP_CONTRACT OFF] kernel-header pragma ([metal_fp_contract=off],
        gh-ocannl-2406). Only an explicit pin counts, never a toolchain default;
        {!Ir.C_syntax.Pure_C_config} defaults to [false]. Read per call: the settings behind it are
        mutable within a process.

        When [true], a [Tile_mma] fallback renders in the form the contraction licence left it, and
        the register-tiled rendering spells a plain-add fallback as an unfused vector multiply then
        add -- both the serial loop's two roundings, which the compiler is forbidden to fuse. When
        [false], the fallback renders fused ({!Low_level.fuse_tile_fallback}), as every tile
        multiply-accumulate computes. *)

    val volatile_serial_accumulation : bool
    (** Workaround for a Metal shader-compiler miscompilation of serial accumulations (observed on
        macOS 15/Metal 3.1-3.2 through macOS 26/Metal 4), in both spellings a reduction can take.
        Named for what it covers rather than for either spelling: it was [volatile_scalar_rmw] while
        only the read-modify-write arm existed (gh-ocannl-782 renamed it).

        The original manifestation: a serial loop accumulating into a loop-invariant address of a
        kernel-parameter-derived pointer — [acc[k] = acc[k] + f(i)] with [k] free of [i] — can
        execute as if the load were hoisted above the loop and the store sunk below it {e without}
        carrying the accumulation, leaving only the last iteration's contribution (scalar losses
        collapsed to the last sample's CE; [w.grad] accumulated only the last batch element).
        Standalone repro: [benchmarks/runners/ocannl/bench_metal_bug.ml].

        The localized manifestation (gh-ocannl-731): after the serial-reduction localizer the
        accumulator is a scope local and the node is stored once, and the same pass corrupts THAT
        form instead — by a data-independent additive constant. Standalone repro and
        one-factor-at-a-time matrix: [benchmarks/runners/ocannl/bench_metal_bug_local.ml], whose
        findings are why the rule keys on statement shape rather than on anything finer (what the
        matrix refuted: docs/agent-notes/backend-dialects-and-idents.md, the Metal
        serial-accumulation bullets).

        When [true]: device reads in reduction-shaped scope-local updates, in [Set] statements that
        read the written node at an index invariant across at least one enclosing serial [for] loop,
        in [Set_dynamic] statements that read the written node with static axes invariant across at
        least one enclosing serial [for] loop, and in [If] guards inside that serial loop
        controlling any of those updates, use expression-level [volatile] pointer casts. The cast
        exists only while rendering those expressions: accumulator declarations, opening reads,
        vectorized/packed paths and MMA reads stay plain. Pointwise updates and non-accumulator
        locals stay untouched. Both decisions are reported per routine by the volatility census
        ({!Ir.C_syntax_intf.volatility_summary}).

        The form matters: the confined volatile-read form costs far less than qualifying the
        accumulator itself, while keeping the standalone reproducer matrix correct row-for-row
        ([bench_metal_bug_local], gh-ocannl-820; the measurements are in the same note). *)
  end

  include Numerics_policy

  (** How loops, barriers and workgroup-shared memory bind to the device's parallel hardware, and
      the allocation granules the workgroup-memory estimates round by. *)
  module type Hardware := sig
    val hardware_index : kind:[ `Grid | `Workgroup ] -> slot:int -> string option
    (** The hardware register expression an annotated loop's index binds to (e.g. ["blockIdx.x"],
        ["gid.y"]), or [None] when the backend cannot bind this axis in hardware — the loop then
        renders as a serial [for] (a legal implementation absent barriers; see
        docs/design/axis-types-for-loops.md §2/§5). Slots are positional: 0 = [.x], 1 = [.y], 2 =
        [.z]. *)

    val barrier_syntax : string option
    (** Workgroup barrier statement ([__syncthreads();] / [threadgroup_barrier(...);]); [None]
        selects serial barrier-fission lowering ({!Serial_workgroup.serialize_workgroup_barriers})
        in [compile_proc] instead of emitting a hardware barrier statement. *)

    val barrier_loop_nounroll_pragma : string option
    (** Pragma line emitted verbatim before a multi-iteration serial [for] loop (or
        {!Low_level.t.Scan_loop}) whose body contains both a barrier ({!Low_level.contains_barrier})
        and a conditional branch ({!Low_level.contains_if}), e.g. [Some "#pragma nounroll"] on HIP
        (gh-ocannl-2535). Branchless barrier loops stay unannotated so hiprtc can still fold their
        offsets without raising VGPR count. [None] (the {!Ir.C_syntax.Pure_C_config} default) emits
        no pragma. *)

    val async_copy : async_copy_syntax option
    (** gh-ocannl-487 phase 2: asynchronous global→workgroup-shared copies (CUDA [cp.async]) for the
        staging loads of software-pipelined tiles ({!Low_level.routine_over.pipelined}). When
        provided, an eligible staging [Set] (a raw same-precision copy of a materialized global into
        an async-eligible pipelined tile) renders as [ac_copy] instead of a load+store through
        registers, so the prefetch issued for iteration [k+1] genuinely overlaps the compute of [k].
        Completion is uniform, not per-group: the rotor loop's body is prefixed with [ac_wait_all]
        followed by a workgroup barrier (re-inserting, for the async arm, exactly the phase opener
        that [Schedule.elide_staged_barriers] elides for synchronous stores — those are published by
        the previous iteration's trailing bracket, an async copy needs its wait BEFORE the
        publishing barrier). Per-statement eligibility is opportunistic: an ineligible staging
        statement (precision conversion, a surviving fringe ternary, a non-global source) keeps the
        plain store, which the same barrier publishes — correctness never depends on which
        statements the arm accepted. [None] (the default, and every backend but CUDA today) keeps
        the portable synchronous rendering everywhere. *)

    val parallel_grid_syntax : [ `None | `Dispatch | `Openmp ]
    (** Pool-backed [Grid] rendering (docs/design/gh-ocannl-164.md): how to render an eligible
        outermost [Grid] loop when [hardware_index] does not bind it. [`Dispatch] emits
        libdispatch's [dispatch_apply] over contiguous chunks (macOS; blocks extension), [`Openmp] a
        [#pragma omp parallel for] over the chunk loop; both runtimes own a single process-global
        thread pool, so no pool state lives in the compiled kernel. [`None] keeps the serial
        fallback. Eligibility is decided per loop by [compile_proc] (see [parallel_grid_safe]);
        [Workgroup] loops always stay serial inside a chunk. *)

    val parallel_grid_chunks : int
    (** Target chunk count for [parallel_grid_syntax] (e.g. a small multiple of the core count); the
        actual count is capped by the loop extent. Values [<= 1] disable parallel rendering. *)

    val shared_decl_prefix : string option
    (** Declaration prefix for workgroup-shared placements ([__shared__ ] / [threadgroup ]); [None]
        declares workgroup-shared tiles as plain block-scope (or heap-spilled) arrays under serial
        barrier-fission lowering ({!Serial_workgroup.serialize_workgroup_barriers}, gh-ocannl-678).
    *)

    val warp_size : int
    (** SIMD-group (warp) width for the warp-shuffle rendering of [Workgroup_reduce] accumulation
        loops (gh-ocannl-462; llm.c's [warpReduceSum]/[blockReduce] idiom). Backends setting this to
        a nonzero power of two must define [ocannl_shfl_xor(value, lane_mask)] overloads in their
        builtins for the supported accumulator precisions (single, and double where it exists), bind
        workgroup slot 0 in [hardware_index], and provide [barrier_syntax] plus [shared_decl_prefix]
        (needed by the two-phase multi-warp form). Those two overloads are all the rendering asks
        for at any storage width: the shuffled value resides at [accum_prec] of the storage
        precision (gh-ocannl-682), and a storage precision whose residency is neither f32 nor f64 is
        refused — as is an RNG-bearing contribution wherever that residency is wider than storage,
        since the serial rendering of one keeps a narrow accumulator ({!Low_level.accum_skip}). [0]
        disables the rendering: [Workgroup_reduce] loops render like [Workgroup] — hardware binding,
        or the serial fallback (which is the correct meaning of a recognized accumulation body on
        CPU backends). *)

    val workgroup_allocation_alignment : int
    (** The granule, in bytes, the device's allocator rounds each [shared_decl_prefix] array up to
        (gh-ocannl-1330), published as
        {!Device_description.codegen_capabilities.workgroup_allocation_alignment} for the
        schedule-level estimate to round each allocation by. Metal: 4 (measured). Default 1. *)

    val workgroup_start_alignment : int
    (** Upper bound on a shared array's start alignment in bytes, published as
        {!Device_description.codegen_capabilities.workgroup_start_alignment}. HIP: 16. Default 1. *)

    val workgroup_reporting_granule : int
    (** The granule, in bytes, the driver rounds a compiled kernel's reported static
        workgroup-shared total ({!Compiled_kernels.record.static_workgroup_bytes}) up to
        (gh-ocannl-2426), published as
        {!Device_description.codegen_capabilities.workgroup_reporting_granule}. Metal: 16
        (measured); CUDA and HIP: 1 (measured). Default 1. *)
  end

  include Hardware

  (** Explicit vector rendering of [Vectorized] loops. *)
  module type Simd := sig
    val vectorize_pragma : string list
    (** Lines emitted verbatim before a [Vectorized]-typed loop's [for] statement (gh-ocannl-164),
        e.g. guarded [#pragma clang loop vectorize(enable)] / [#pragma GCC ivdep]. An empty list
        renders the loop as a plain serial [for] — the legal fallback, mirroring
        [hardware_index = None]. Used when explicit vector emission ([vector_file.bytes]) is
        disabled or the loop body is ineligible for it. *)

    val vector_file : Vector_file.t
    (** The vector register file of the explicit-SIMD renderings, its width and its register count
        as one value (gh-ocannl-1399), so that a backend overriding the width cannot inherit a count
        of [0] and silently lose the register tile.

        The width ([vector_file.bytes]): vector register width in bytes for explicit SIMD rendering
        of [Vectorized] loops via GCC/Clang vector extensions (the [Vectorized] codegen follow-up of
        gh-ocannl-164 / archive/docs/proposals/watch-ocannl-README-md-347818d3.md): eligible loop
        bodies emit vector-typed loads, arithmetic and stores in [lanes = bytes / element size]
        chunks plus a serial remainder loop, instead of relying on the compiler's auto-vectorizer
        (which e.g. cannot reassociate strict-FP reductions — the [Vectorized] retype carries that
        permission, like [Swap]). A recognized accumulation body renders as independent accumulator
        chains with a horizontal reduce at loop exit (gh-ocannl-468; [`Vec_extensions] only). [0]
        disables explicit emission ([vectorize_pragma] fallback).

        The count ([vector_file.registers], gh-ocannl-1285): what the register-tiled [Tile_mma]'s
        column cap {!Register_tile.rn_cap} fits to, the same file the backend reports as
        [hardware_limits.simd_vector] so the seeding and this renderer agree. [0] where the width is
        [0], and on the [`Packed_struct] backends, which render no register tile. *)

    val vector_style : [ `Vec_extensions | `Packed_struct ]
    (** How eligible [Vectorized] loops emit explicit vector code when [vector_file.bytes > 0].
        [`Vec_extensions] (CPU): GCC/Clang [vector_size] types, unaligned [__builtin_memcpy]
        loads/stores, vector-infix arithmetic. [`Packed_struct] (GPU, gh-ocannl-463; llm.c's
        [Packed128], llmc/cuda_utils.cuh): the backend's [vec_typ_of_prec] aggregate is loaded and
        stored through [reinterpret_cast] at guaranteed-aligned offsets — the 128-bit LDG/STS
        transactions that bandwidth-bound kernels need — while the arithmetic stays scalar in a
        per-lane loop over the pack's [.v] payload (on GPU the payoff is memory transactions, not
        SIMD ALUs; per-lane [fmaf]/[fma] also matches the serial path's rounding exactly).
        [`Packed_struct] eligibility additionally requires every vector-accessed node to be
        materialized (device buffers and pool offsets are [Ops.buffer_alignment]-aligned, stack and
        workgroup-shared arrays only element-aligned) and every access's non-loop offset
        contribution to be a lane multiple. *)

    val aligned_local_attr : string option
    (** Declaration suffix aligning stack-allocated local arrays for SIMD access, e.g.
        [__attribute__((aligned(32)))] (gh-ocannl-164). Applies to the plain stack-array branch
        only, never to workgroup-shared placements. *)
  end

  include Simd

  (** Where a kernel's private arrays live, and whether a large kernel renders as parts. *)
  module type Kernel_layout := sig
    val outline_part_weight : unit -> int option
    (** gh-ocannl-1603: [Some w] when a kernel whose top-level statements weigh more than [16 * w]
        ({!Kernel_outline.groups}) is rendered OUTLINED -- its statements packed in order into parts
        of about [w] each, every part a [noinline] function the kernel calls in turn -- because a C
        compiler's cost grows faster than linearly in a function's size. [None] renders every kernel
        whole. Only a host C backend can outline: a part is an ordinary function call. *)

    val private_array_cell : Ops.prec -> private_array_cell option
    (** Physical cell type and codecs for thread-private arrays that cannot use the native type. The
        codecs act on values at logical storage precision, preserving the existing rounding points.
        The cell preserves the native size and alignment, and all-zero bytes encode zero. [None]
        uses the native type directly. *)

    val heap_local_arrays : bool
    (** Whether a [Local]-placement array past the stack budget is declared on the heap
        (gh-ocannl-1669): the routine's function-scope arrays beyond [routine_stack_locals_bytes], a
        pool-parallel [Grid] chunk's privatized tiles beyond [chunk_stack_locals_bytes], smallest
        first on the stack. A heap array is [malloc]ed ([calloc]ed where its declaration
        zero-initializes) [Ops.buffer_alignment]-aligned where the stack array would be declared,
        and freed at the end of the same scope. GPU backends use [false], the
        {!Ir.C_syntax.Pure_C_config} default. *)

    val serial_device_scratch_budget : unit -> int option
    (** Maximum combined aligned private array bytes to leave in a one-thread kernel's local memory.
        Past the budget the ordinary function-scope private arrays become slices of one scratch
        parameter. [None] keeps the backend's ordinary declarations. *)
  end

  include Kernel_layout

  (** Tile-MMA emission for [Low_level.Tile_mma] and the facts about it the cost model and the
      workgroup-memory estimates read. *)
  module type Mma := sig
    val mma_syntax :
      (d_prec:Ops.prec ->
      a_prec:Ops.prec ->
      b_prec:Ops.prec ->
      ta:bool ->
      tb:bool ->
      m:int ->
      n:int ->
      k:int ->
      d:mma_operand ->
      a:mma_source ->
      b:mma_source ->
      mma_emission option)
      option
    (** Cooperative tile-MMA emission for [Low_level.Tile_mma] (docs/design/tensorize-mma.md §4):
        given the per-operand precisions (the backend decides which combinations its units support —
        Metal advertises uniform storage triples but can select an f32 accumulator internally for
        its wide-f16 arm; CUDA wmma's flagship combination is mixed f16×f16→f32), the
        transposed-storage flags [ta]/[tb] (the operand's stored layout is the transpose of its role
        — load tiles with the hardware transpose flag and swapped offset arithmetic), the covered
        block extents [m]/[n]/[k], and per operand its leading-dimension stride in elements, its
        address space and its physical layout ({!Ir.C_syntax_intf.type-mma_layout}) — plus, for [d],
        a pointer expression to the tile base (already offset) — emit the intrinsic sequence
        (fragment declarations / loads / mma steps / stores) executed by every lane of the enclosing
        lane loop. Return [None] to decline a particular call (unsupported precision combination,
        extents not multiples of the intrinsic tile, thread-space operand, a swizzled layout the arm
        has no load form for) — the caller then renders the scalar [fallback] under an
        [if (lane == 0)] guard, which is also the path when the whole hook is [None] (cc, and any
        backend until wired).

        Acceptance is thus decided without the a/b tile addresses: an accepting arm returns an
        {!Ir.C_syntax_intf.type-mma_emission} that the caller applies to them once it stands where
        they are renderable. Callers that only need to know whether a call is supported — the
        fragment scope deciding whether to alias its accumulator back to the backing target — test
        the outer option and never apply the emission.

        Accepting a [`Swizzled_b128] operand is a promise that it was consumed through a
        swizzle-aware load. {!mma_operand_loads} distinguishes that instruction from swizzle-aware
        gathers in the rendering census. An arm without a swizzle-aware load must decline the call.
    *)

    val mma_operand_loads :
      a_prec:Ops.prec ->
      b_prec:Ops.prec ->
      d_prec:Ops.prec ->
      scope:Device_description.mma_emission_scope ->
      ta:bool ->
      tb:bool ->
      a:Device_description.mma_operand_place ->
      b:Device_description.mma_operand_place ->
      Device_description.mma_operand_load * Device_description.mma_operand_load
    (** How an accepted {!mma_syntax} call loads its [a] and its [b] operand. Shared-swizzled
        operands can also use byte gathers, so layout alone cannot establish [ldmatrix] emission:
        derive it from the rule the emission itself applies. Read twice, so the two cannot drift: by
        the rendering census ([Mma_intrinsics_ldmatrix] when either is an [Ldmatrix]) and, published
        as {!Device_description.codegen_capabilities.mma_operand_loads}, by the cost model's load
        tie-break (gh-ocannl-1254). Backends without mma arms inherit
        {!Device_description.gathered_operands}. *)

    val mma_operand_fragments :
      a_prec:Ops.prec ->
      b_prec:Ops.prec ->
      d_prec:Ops.prec ->
      scope:Device_description.mma_emission_scope ->
      Device_description.mma_fragments option
    (** How an accepted call for these storage precisions, in this emission scope, loads its operand
        fragments ({!Device_description.mma_fragments}); published as
        {!Device_description.codegen_capabilities.mma_operand_fragments} (gh-ocannl-1254). State it
        beside the loops the hook emits. Default [None]: undescribed, so the cost model counts no
        loads. *)

    val mma_arm :
      a_prec:Ops.prec ->
      b_prec:Ops.prec ->
      d_prec:Ops.prec ->
      scope:Device_description.mma_emission_scope ->
      Device_description.mma_arm option
    (** The arm {!mma_syntax} ([Mma_per_statement]) or {!mma_fragment_syntax} ([Mma_fragment_scope])
        selects for these storage precisions under the current numerics policy (gh-ocannl-1153),
        published as {!Device_description.codegen_capabilities.mma_arm} and so into the schedule
        cache's identity. Derive it from the very combination table and floors those hooks dispatch
        on — a second copy would let a code change to the hooks' arm choice leave the identity
        alone. Where several arms compete for a triple (CUDA), resolve them once and have the hooks
        match on the result ([Cuda_mma.resolve_arm], gh-ocannl-1232) rather than restate a dispatch
        order here. [None] for a combination neither hook has an arm for, and everywhere on a
        backend without them. *)

    val mma_fragment_syntax :
      (d_prec:Ops.prec ->
      a_prec:Ops.prec ->
      b_prec:Ops.prec ->
      m:int ->
      n:int ->
      k:int ->
      fragment:string ->
      target:mma_operand ->
      a:mma_source ->
      b:mma_source ->
      body:(unit -> PPrint.document) ->
      PPrint.document option)
      option
    (** Rendering of a marked cross-reduction accumulator lifetime. The callback receives the
        backing target and one representative [Tile_mma]'s operands/shape, so it can decline before
        forcing [body]. When accepted, forcing [body] renders its [Tile_mma] with [d] identified as
        [`Fragment fragment], allowing the backend to emit update-only MMA steps between one outer
        fragment load and store.

        Only [target] carries a pointer: it is the one operand this emission addresses (the fragment
        load and store bracketing the reduction). [a] and [b] arrive as
        {!Ir.C_syntax_intf.type-mma_source} — extents, space and layout to decide acceptance by, no
        address — because they are addressed by the nested [Tile_mma]s, each at its own position
        inside the reduction loop. *)

    val mma_kernel_prologue :
      workgroup_threads:int -> triples:(Ops.prec * Ops.prec * Ops.prec) list -> string list
    (** Kernel-scope lines — declarations and their setup — that the tile-MMA emissions of one
        kernel share, given the launch's workgroup thread count and the [(d, a, b)] storage triples
        of the emissions the hooks accepted in it (gh-ocannl-1255, gh-ocannl-2372). [compile_proc]
        places them once, after the local declarations and before the main logic; every emission
        scope accessing them opens and closes with a workgroup barrier. Metal's converted
        destination boundary is the one non-empty case: one 64-float [threadgroup] scratch slot per
        simdgroup serves every converted scope in the kernel. Default: none. *)

    val mma_kernel_workgroup_bytes :
      workgroup_threads:int -> triples:(Ops.prec * Ops.prec * Ops.prec) list -> int
    (** The workgroup-shared bytes {!mma_kernel_prologue} declares for this workgroup size and these
        triples, derived from the same predicate, so [Schedule.check_hardware_limits_classified]'s
        estimate cannot drift from the kernel. The estimate passes the triples of EVERY [Tile_mma]
        statement of the kernel — including those a hook then declines (extents, spaces, layouts),
        which the renderer does not pass — so it is an upper bound. Default 0. *)
  end

  include Mma

  (** How a routine log statement is formatted and emitted. *)
  module type Logging := sig
    val full_printf_support : bool
    (** Whether the dialect's [printf] prints a float with [%g]. Without it a routine log prints a
        float as an integer, scaled by 1000 ([%de-3]). [log_value_args] widens narrow-float values
        ([Half_prec], [Bfloat16_prec], [Fp8_prec]) to [Ops.single] through {!convert_precision}
        before guarding and formatting them, so only wide floating-point or integer expressions are
        formatted. *)

    val uint4x32_log_lane : PPrint.document -> int -> PPrint.document
    (** Lane [i] (0 to 3) of a [uint4x32] value, as a [%u] routine-log argument. A [uint4x32] value
        is a struct ([uint4x32_t], C/CUDA/HIP) or a vector ([uint4], Metal), never a number, so the
        float formatting {!full_printf_support} selects does not apply to it: a log statement prints
        its four lanes as unsigned integers instead. Coupled to [typ_of_prec]'s spelling of
        [Uint4x32_prec]. *)

    val log_index_arg : PPrint.document -> string * PPrint.document
    (** How a value of {!loop_index_type} is passed to a log statement: the printf conversion
        specification to splice into the format string, and the argument document, cast where the
        backend's variadic logging call needs a different type than the loop index's own.

        A loop index is [int32_t]/[int] normally but 64-bit under [large_models], and the conversion
        has to track that width: passing a 64-bit argument to [%d] is a variadic type mismatch --
        undefined behaviour on the printf paths, a compile error on Metal's [os_log], and wrong
        digits for values past 32 bits either way.

        Coupled to [loop_index_type] and to [log_channel]: a backend that spells the loop index as
        its own type, or logs through a call whose conversions are not C's, overrides this
        alongside. *)

    val log_channel : log_channel
    (** How routine-log statements are delivered by kernels of this backend: file parameter with
        [FILE*] management, integer log-id parameter with device [printf], or Metal [os_log]. *)
  end

  include Logging
end
