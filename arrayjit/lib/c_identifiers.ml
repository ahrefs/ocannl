open Base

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

(** The names defined by a backend's builtins table (the keys of its
    [(name, definition, dependencies)] entries), for its [ident_blacklist]. A node taking one of
    these names both shadows the definition and, since
    {!C_syntax.C_syntax.filter_and_prepend_builtins} selects entries by searching the rendered
    kernel for their key, drags the definition into a kernel that never calls it. *)
let builtin_idents builtins = List.map builtins ~f:(fun (key, _, _) -> key)

(** The definitions a use of [keys] needs from a [(name, definition, dependencies)] builtins table:
    the entries for [keys] and, recursively, their dependencies, in TABLE order -- which is the
    order the table's definitions rely on (a macro's guard names the macros above it). How
    {!C_syntax.C_syntax.filter_and_prepend_builtins} assembles a kernel's prelude, and how a probe
    outside the backend compiles a builtin the way a kernel does. *)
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

(** The cc builtin a whole-vector widening bridge from 16-bit storage [store_prec] (bf16 or fp16) to
    [lanes] lanes of [prec] calls, [None] for any other storage precision. An f32 bridge at 4, 8 or
    16 lanes -- the widths an x86 register holds, the first also NEON's -- names its width's macro,
    whose arm is one packed instruction where the target has it (gh-ocannl-1072; the 4-lane macro's
    aarch64 arm, gh-ocannl-1158); any other bridge names the portable macro, which the
    width-specific ones fall back to. [Vector_spelling.vec_bridge] renders the call and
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

(** The words the C language itself reserves, plus the scaffolding names {!C_syntax}'s rendering
    emits unconditionally. Shared by every C-family backend through {!C_syntax.Pure_C_config}, and
    by {!C_syntax.C_syntax.kernel_ident}: a routine and a tensor node are both plain identifiers in
    the emitted source, so they are unsafe on exactly the same words.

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

    So this table constrains routine names only ({!C_syntax.C_syntax.kernel_ident}) and is
    deliberately kept out of [ident_blacklist]: adding it there would rename tensor nodes --
    [Tensor.unop]'s [~op_label]s are exactly these words ([exp], [log], [sqrt], [tanh]) -- churning
    goldens to prevent a collision that cannot happen. The names a rendering actually CALLS are a
    separate concern already covered by {!op_syntax_idents}, which is what stops a node from
    shadowing a callee the same kernel invokes. *)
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
      (** The backend's routine-name mangling ({!C_syntax.C_syntax.kernel_ident}). *)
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
