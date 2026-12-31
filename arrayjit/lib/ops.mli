open Base

(** Operation types shared by all backends; and precision types. *)

(** {2 *** Precision ***} *)

type uint8_elt = Bigarray.int8_unsigned_elt
type uint16_elt = Bigarray.int16_unsigned_elt
type int32_elt = Bigarray.int32_elt
type float16_elt = Bigarray.float16_elt
type float32_elt = Bigarray.float32_elt
type float64_elt = Bigarray.float64_elt
type int64_elt = Bigarray.int64_elt

type ('ocaml, 'impl) precision =
  | Byte : (char, uint8_elt) precision
  | Uint16 : (int, uint16_elt) precision
  | Int32 : (int32, int32_elt) precision
  | Uint32 : (int32, int32_elt) precision
      (** Using int32_elt representation but treating as unsigned *)
  | Int64 : (int64, int64_elt) precision
  | Uint64 : (int64, int64_elt) precision
      (** Using int64_elt representation but treating as unsigned *)
  | Uint4x32 : (Stdlib.Complex.t, Bigarray.complex64_elt) precision
      (** A 128-bit value that corresponds to e.g. CUDA's uint4 type. Luckily, the OCaml Bigarray
          library supports complex64_elt which is a 128-bit value, so we avoid dims conversions. *)
  | Half : (float, float16_elt) precision
  | Bfloat16 : (int, uint16_elt) precision  (** Using uint16 representation for now *)
  | Fp8 : (char, uint8_elt) precision  (** Using uint8 representation for now *)
  | Single : (float, float32_elt) precision
  | Double : (float, float64_elt) precision
[@@deriving sexp_of]

type prec =
  | Void_prec
  | Byte_prec of (char, uint8_elt) precision
  | Uint16_prec of (int, uint16_elt) precision
  | Int32_prec of (int32, int32_elt) precision
  | Uint32_prec of (int32, int32_elt) precision
  | Int64_prec of (int64, int64_elt) precision
  | Uint64_prec of (int64, int64_elt) precision
  | Uint4x32_prec of (Stdlib.Complex.t, Bigarray.complex64_elt) precision
  | Half_prec of (float, float16_elt) precision
  | Bfloat16_prec of (int, uint16_elt) precision
  | Fp8_prec of (char, uint8_elt) precision
  | Single_prec of (float, float32_elt) precision
  | Double_prec of (float, float64_elt) precision

val byte : prec
val uint16 : prec
val int32 : prec
val uint32 : prec
val int64 : prec
val uint64 : prec
val uint4x32 : prec
val half : prec
val bfloat16 : prec
val fp8 : prec
val single : prec
val double : prec

val all_precs : prec list
(** Canonical witnesses for every precision, including [Void_prec]. [prec] carries GADT witnesses,
    so its enumeration cannot use [@@deriving enumerate]. *)

(** Families describe arithmetic, not the Bigarray representation: bf16 and fp8 are floats despite
    integer storage witnesses. [Uint4x32_prec] is packed RNG state, not a scalar integer;
    [Void_prec] represents no value and belongs to neither arithmetic family. *)
type prec_family = No_value | Scalar_integer | Packed_integer | Scalar_float

val prec_family : prec -> prec_family

val is_integer : prec -> bool
(** Scalar integer arithmetic only; excludes packed [uint4x32] and [Void_prec]. *)

val debug_fill_value : prec -> float option
(** What the [debug_fill_fresh_outputs] key writes into a cell of a fresh output stored at [prec]
    (gh-ocannl-1873), as the [float] host writers take it: NaN for a float storage, because a read
    of it survives every later reduction visibly, and for an integer storage, which has no NaN, the
    alternating byte pattern [0xA5] across its width, rounded to a [float] for the 64-bit ones: far
    from any index or count a kernel computes, and readable as a pattern in a dump. [None] for the
    packed RNG state and [Void_prec], which hold no scalar value. *)

val is_float : prec -> bool

val scalar_precs : prec list
(** Scalar arithmetic formats, including integer and floating-point formats. *)

val integer_precs : prec list
val float_precs : prec list

val storage_precs : prec list
(** All storage-bearing formats, including packed RNG state; [Void_prec] is excluded. Backend
    rendering sweeps use this set even though individual operators can reject particular pairs. *)

val index_prec : unit -> prec
(** Returns the precision to use for indexing arithmetic: {b signed} int32, or int64 under the
    [large_models] setting (docs/design/signed-index-precision.md). Signedness makes machine index
    arithmetic agree with mathematical integers (no wrap traps for negative intermediates such as
    convolution [offset = -padding] forms), and is friendlier to C compilers than defined-wrap
    unsigned. Unsigned precisions remain for {e data} domains only (uint4x32 RNG state, uint8/uint32
    stored values such as class IDs). Int32 overflow is excluded by contract, not by widening: every
    per-node (padded) element count must fit int32 unless 64-bit indices are in use -- enforced once
    per node by {!Tnode.Create.node} forcing dims. [large_models] still selects the 64-bit width
    here pending the tnode-granular, interval-driven codegen resolution (which also needs a separate
    resolution for the Metal pool-slot width before the flag can be retired). *)

val is_up_to_fp16 : prec -> bool

val is_narrow_float : prec -> bool
(** The floating-point formats narrower than f32: the ones a CPU has no arithmetic for, so that
    every operator over them is a widen/op/narrow round-trip through f32 (gh-ocannl-517). Integer
    precisions are excluded — their arithmetic is native at every width. *)

val exceeds_fp16_cutoff : float -> bool
(** Whether a constant is too large to be safe in a half-precision node. The cutoff
    ([check_half_prec_constants_cutoff], default 2^14) sits well below fp16's 65504 max finite: it
    is headroom against overflow during {e arithmetic} on the constant, not a representability test.

    Both infinities are therefore out of scope by construction, not by exception (gh-ocannl-547).
    They are exactly representable in IEEE binary16; they are emitted deliberately as
    {e reduction identities} — see {!neutral_elem}, whose [Max] is [neg_infinity] and [Min] is
    [infinity], with {!C_syntax} rendering them as [(-INFINITY)] / [INFINITY] and the GPU backends
    converting through [__float2half] / [__double2half] / a [(half)] cast, all of which map
    infinities per IEEE; and no arithmetic can push an infinity past a finite bound, so there is no
    headroom to preserve. An identity is a sentinel arithmetic is expected to {e consume}, not to
    accumulate.

    Refusing them made every fp16 max-reduction — hence every fp16 softmax, hence every attention
    model at f16 — fail during lowering, on every backend. NaN is likewise out of scope: the
    comparison is false for it. *)

val sexp_of_prec : prec -> Sexp.t
val prec_of_sexp : Sexp.t -> prec
val prec_string : prec -> string
val prec_of_string : string -> prec
val equal_prec : prec -> prec -> bool

val exact_int_cutoff : float
(** Strict exact-integer cutoff: [2^53]. *)

val float_exact_int_limit : prec -> float option
(** The largest magnitude up to which a float precision represents every integer exactly. bfloat16
    has 7 mantissa bits, hence 256 -- not fp16's 2048 (witness: 257 is unrepresentable in bfloat16).
    fp8 is conservatively 8 (covers both e4m3 and e5m2). *)

val integer_range : prec -> (float * float) option
(** The endpoints of a scalar integer precision, as floats. The int64 and uint64 upper endpoints
    round outward: 2^63 - 1 and 2^64 - 1 are not floats. *)

val integer_constant_converts : prec -> float -> bool
(** Whether C's conversion of the floating constant [c] to the scalar integer precision [prec] is
    defined: [c] is finite and its truncation toward zero fits [prec]'s range, so byte [255.75]
    converts to 255 and unsigned [-0.75] to 0, while [300.], [-1.] at an unsigned precision, either
    infinity and NaN do not (C11 6.3.1.4: the behaviour is undefined, and clang drops the store,
    gh-ocannl-2085). False at every precision that is not a scalar integer one. *)

val promoted_to_int : prec -> bool
(** Whether C's integer promotion evaluates an operator at this precision in [int], so that its
    result can leave the precision's range before anything converts it back (gh-ocannl-1884). Every
    backend's dialect promotes as C does, with a 32-bit [int]. *)

val operator_prec : prec -> prec
(** The precision an operator evaluated at [prec] computes its result in: [int32] where
    {!promoted_to_int}, otherwise [prec]. A leaf, by contrast, is converted to [prec] itself. *)

val integer_leaf_holds : prec -> float -> bool
(** Whether the float [c] renders as a leaf of integer precision [prec] with its value unchanged:
    integral, in [prec]'s own range, and below {!exact_int_cutoff}. An operator can leave that range
    where a leaf cannot, since {!operator_prec} is wider at byte and uint16, and unsigned arithmetic
    wraps (gh-ocannl-2018). For [Add], [Sub] and [Mul] over integral doubles this is also the proof
    that double arithmetic computed [c] exactly: rounding is monotonic, so a true result at or past
    the cutoff rounds to at or past it, which also keeps the outward-rounded 64-bit endpoints of
    {!integer_range} out of the question. *)

val widens_exactly : from:prec -> to_:prec -> bool
(** Whether every value of precision [from] converts to [to_] exactly, so that a conversion through
    [to_] is the identity on it: equal precisions; a float widening (fp8 into any wider float --
    both e4m3 and e5m2 fit half's and bfloat16's exponent ranges and significands -- half or
    bfloat16 into single or double, single into double); an integer precision into one whose range
    holds its range; or an integer precision into a float that represents its whole range exactly
    ({!float_exact_int_limit}), the case gh-ocannl-1884 added: byte into bfloat16, uint16 into
    single, int32 into double, but neither uint16 into half nor uint32 into single. *)

val compare_prec : prec -> prec -> int
val prec_in_bytes : prec -> int

val significand_bits : prec -> int
(** The significand width of a floating-point precision, the implicit leading bit included: a format
    with [p] such bits holds every integer up to [2^p] exactly. 53 for double, 24 for single, 11 for
    half, 8 for bfloat16 and 3 for fp8 (e5m2: two stored mantissa bits). The one table behind
    exactness bounds such as [schedule_bench]'s and the tests' [Ll_test.exact_partials ~sig_bits]
    (gh-ocannl-1741). Raises [Invalid_argument] on a non-float precision, which has no significand.
*)

val buffer_alignment : int

val promote_prec : prec -> prec -> prec
(** Prefer precision which is more likely to remain functional in the resulting computations.
    uint4x32 always dominates, because operations that work on uint4x32 do not support other
    precisions. Otherwise, fractional number precisions dominate; within them, larger dynamic range
    precisions dominate. *)

val pack_prec : ('ocaml, 'elt_t) precision -> prec

type 'r apply_prec = { f : 'ocaml 'elt_t. ('ocaml, 'elt_t) precision -> 'r }

val apply_prec : ?default:'a -> 'a apply_prec -> prec -> 'a
val c_typ_of_prec : prec -> string
val vec_unop_lanes : prec -> int
val c_vec_typ_of_prec : length:int -> prec -> string

(** {2 *** Operations ***}

    See: {{:https://github.com/tinygrad/tinygrad/blob/master/tinygrad/ops.py#L123} tinygrad ops},
    {{:https://docs.nvidia.com/cuda/cuda-math-api/index.html} CUDA Math API} (intrinsics).

    This is a redundant set of operations, aiming to expose hardware-supported "intrinsics", to
    reduce the need for backends to pattern-match and optimize. Also for convenience. *)

type binop =
  | Arg1
  | Arg2
  | Add
  | Sub
  | Mul
  | Div
  | ToPowOf
  | Relu_gate
  | Satur01_gate
  | Max
  | Min
  | Mod
  | Cmplt
  | Cmple
  | Cmpeq
  | Cmpne
  | Or
  | And
  | Threefry4x32_crypto
      (** 4x32-bit Threefry PRNG, 20-round cryptographic version. Requires a 128-bit key and a
          128-bit counter and outputs a 128-bit value (precision [Uint4x32]). *)
  | Threefry4x32_light
      (** 4x32-bit Threefry PRNG, 2-round light version (as in JAX/XLA). Requires a 128-bit key and
          a 128-bit counter and outputs a 128-bit value (precision [Uint4x32]). *)
  | Uint4x32_to_prec_uniform_lane
      (** Extracts one lane of the packed uniform conversion: the first argument is a Uint4x32
          block, the second an integer lane index in [\[0, vec_unop_lanes prec)]; the result is lane
          [i] of {!vec_unop.Uint4x32_to_prec_uniform} applied to the block, guaranteed
          bitwise-identical to the corresponding vectorized store. IR-internal (gh-509 task 4):
          minted by the virtualizer to inline packed-uniform results per cell; not exposed in the
          user-facing syntaxes. Heterogeneous: the arguments must not be converted to the result
          precision. *)
[@@deriving sexp_of, compare, equal, enumerate]

type unop =
  | Identity
  | Relu
  | Satur01  (** Saturate (truncate) to within the interval [[0; 1]]. *)
  | Exp
  | Log
  | Exp2
  | Log2
  | Sin
  | Cos
  | Sqrt
  | Recip
  | Recip_sqrt
  | Neg
  | Trunc  (** Truncate toward zero to an integer value (matches a C [(int)] cast). *)
  | Tanh_approx
  | Not  (** 0. -> 1. | _ -> 0. *)
  | Uint4x32_to_prec_uniform1
      (** Non-vectorized variant of [Uint4x32_to_prec_uniform] that converts the given Uint4x32 to a
          single value of the output precision. Less bit-efficient but operates poitwise. For random
          bits, the result is uniform over the range of the precision for integer precisions, and
          over the range \[0.0, 1.0) for floating point precisions. *)
[@@deriving sexp_of, compare, equal, enumerate]

type vec_unop =
  | Uint4x32_to_prec_uniform
      (** Converts the given Uint4x32 to the precision of the output in a bit-efficient manner. For
          random bits, the result is uniform over the range of the precision for integer precisions,
          and over the range \[0.0, 1.0) for floating point precisions. When used in an access
          pattern, the indices are converted to a byte offset depending on the given precision.
          NOTE: this operation, unlike any others, impacts projections and shape inference (one
          input cell corresponds to a few output cells). *)
[@@deriving sexp_of, compare, equal, enumerate]

type ternop =
  | Where  (** Where(a,b,c): if a then b else c *)
  | FMA  (** FMA(a,b,c): (a * b) + c, non-accumulating *)
  | Mul3  (** Mul3(a,b,c): a * b * c, non-accumulating *)
[@@deriving sexp_of, compare, equal, enumerate]

type op = Ternop of ternop | Binop of binop | Unop of unop [@@deriving sexp_of]

(** {2 Operand evaluation}

    Which of an operator's operands actually evaluate — decided here, next to the op definitions,
    and nowhere else (gh-ocannl-582). An operator whose rendering discards or short-circuits an
    operand is a fact three unrelated passes have to agree on:

    - the renderers ({!binop_c_syntax}, {!ternop_c_syntax} and every backend's shadowing
      [binop_syntax] / [ternop_syntax], plus [C_syntax.pp_scalar], which emits a projection's
      selected operand alone) decide what a kernel actually evaluates;
    - {!Low_level.affine_accesses} enumerates the accesses an unevaluated operand does not make;
    - {!Cost_model}'s upper and floor walks charge, respectively, the most and the least an operand
      tree can cost, and its certainty pre-pass decides whose reads are conditional.

    They drifted apart three times in one review because each restated the same case analysis. Both
    classifiers below are matched exhaustively (no wildcard arm), so adding an operator to {!binop}
    or {!ternop} forces the decision here, and every consumer inherits it. The renderers are checked
    against it rather than consulting it — see {!C_syntax.operand_conditionality_violations}.

    The classification says which operands a rendering is REQUIRED to leave unevaluated, at most.
    One per-instance exception evaluates more (gh-ocannl-1622): a backend with a branchless
    [select_blend_syntax] evaluates every arm of a value select that its backend policy and
    {!Low_level.speculable_select} admit. Floors over this classification stay floors. *)

type binop_conditionality =
  | Both_operands  (** Both operands are always evaluated. *)
  | Gated_second
      (** The first operand is always evaluated, the second one only when the first passes a test:
          the C-family renderings are [&&], [||] and the gates' [?:]. Under a guards-taken upper
          bound the second operand counts; under a guards-never-taken floor it does not. *)
  | Only_first
      (** A projection: the operator {e is} its first operand, and the second one is never rendered,
          hence never evaluated — it costs nothing and accesses nothing under any bound. *)
  | Only_second  (** A projection onto the second operand; the first is never rendered. *)
[@@deriving sexp_of]

type ternop_conditionality =
  | All_three  (** All three operands are always evaluated. *)
  | Cond_and_one_arm
      (** The first operand (the condition) is always evaluated, then exactly one of the second and
          third: the renderings are short-circuiting [?:] on every backend, deliberately so — MSL's
          [select] would evaluate both arms and defeat the range guards that lower to [Where] (see
          [Metal_backend]'s [ternop_syntax]). *)
[@@deriving sexp_of]

val binop_conditionality : binop -> binop_conditionality
val ternop_conditionality : ternop -> ternop_conditionality

val neutral_elem : binop -> float
(** Either the left-neutral or right-neutral element of the operation. Unspecified if the operation
    does not have a neutral element.

    [Add]'s is [+0.], deliberately not IEEE's additive identity [-0.] (gh-ocannl-1457): two zeros
    sum to [-0] only when both are [-0], so a [+0] start makes every all-zero sum [+0] on every
    schedule, while zero-fringe padding, tensor-core K-padding and split partials add [+0] terms
    that a [-0] start would make the sign depend on. The decision record:
    docs/agent-notes/backend-precision-and-simd.md, pinned by [test/operations/sum_signed_zero]. *)

val neutral_elem_at : prec -> binop -> (float, int64) Either.t
(** {!neutral_elem} as a slot of [prec] holds it, for lowering, where the node's precision is known.
    [neutral_elem] itself stays the operator's: shape inference reads the accumulation off it before
    any precision is settled, and a non-finite answer is what makes it clamp a padded window
    (gh-504).

    [Max]'s and [Min]'s infinities reach no integer slot: the conversion is undefined behaviour, and
    clang dropped the whole accumulation over it (gh-ocannl-2081). There the neutral element is the
    range's other end. [First c] is a [Constant], [Second bits] a [Constant_bits]: an upper bound
    above 2^24 goes as bits, since Metal has no [double] to read [2147483647.0] at and 2^63-1 and
    2^64-1 have none anywhere ([Uint64]'s bit pattern is [-1L]).

    [Satur01_gate]'s [0.5] is no integer: such a slot holds [0], which closes the gate. *)

val interpret_binop : binop -> float -> float -> float
val interpret_unop : unop -> float -> float
val interpret_ternop : ternop -> float -> float -> float -> float
val is_binop_nice_infix : binop -> bool
val binop_cd_syntax : binop -> string

val binop_cd_fallback_syntax : binop -> string
(** In the %cd syntax, we support uncurried notation for binary ops in addition to the infix
    notation. *)

val c_float_literal : prec -> string -> string
val c_sat01_gate_condition : string * string
val binop_c_syntax : prec -> binop -> string * string * string
val assign_op_cd_syntax : initialize_neutral:bool -> binop -> string

val unop_cd_syntax : unop -> string
(** Note: currently we do not support unary prefix symbols. *)

val vec_unop_cd_syntax : vec_unop -> string
val unop_c_syntax : prec -> unop -> string * string
val vec_unop_c_syntax : prec -> vec_unop -> string * string

val ternop_cd_syntax : ternop -> string
(** In the %cd syntax, we use uncurried notation for ternary ops. *)

val ternop_c_syntax : prec -> ternop -> string * string * string * string

val no_plain_uint4x32_conversion_message : to_:prec -> string
(** gh-ocannl-1785: what a plain conversion out of packed RNG state means -- nothing, on every
    backend. A [uint4x32] block holds 128 random bits; which of them make a scalar, and how, is what
    the uniform operators name ([Uint4x32_to_prec_uniform1], [Uint4x32_to_prec_uniform], and
    [Uint4x32_to_prec_uniform_lane], which names the lane). Metal used to read a plain conversion as
    the uniform one and CUDA/HIP as lane 0's bits; every backend's [convert_precision] now raises
    this one refusal instead. *)

val no_plain_uint4x32_conversion : to_:prec -> 'a
val c_convert_precision : from:prec -> to_:prec -> string * string

(** {2 *** Pointer representation ***} *)

type voidptr = unit Ctypes.ptr

val sexp_of_voidptr : voidptr -> Sexp.t

(** {2 *** External FFI declarations ***} *)

type axis_padding = { left : int; right : int } [@@deriving sexp, equal]

external bfloat16_to_single : (int[@untagged]) -> (float[@unboxed])
  = "arrayjit_bfloat16_to_single" "arrayjit_bfloat16_to_single_unboxed"
[@@noalloc]

external single_to_bfloat16 : (float[@unboxed]) -> (int[@untagged])
  = "arrayjit_single_to_bfloat16" "arrayjit_single_to_bfloat16_unboxed"
[@@noalloc]

external half_to_single : int -> float = "arrayjit_half_to_single"
external single_to_half : float -> int = "arrayjit_single_to_half"

external fp8_to_single : (int[@untagged]) -> (float[@unboxed])
  = "arrayjit_fp8_to_single" "arrayjit_fp8_to_single_unboxed"
[@@noalloc]

external single_to_fp8 : (float[@unboxed]) -> (int[@untagged])
  = "arrayjit_single_to_fp8" "arrayjit_single_to_fp8_unboxed"
[@@noalloc]

external double_to_fp8 : (float[@unboxed]) -> (int[@untagged])
  = "arrayjit_double_to_fp8" "arrayjit_double_to_fp8_unboxed"
[@@noalloc]
(** One-step f64 -> e5m2, for the host side (an OCaml float is a double) and for the C backends'
    [Double_prec] sources. Narrowing via f32 first rounds twice, which disagrees with the GPU fp8
    types for values just off an f32 tie (gh-ocannl-648). *)

external double_to_bfloat16 : (float[@unboxed]) -> (int[@untagged])
  = "arrayjit_double_to_bfloat16" "arrayjit_double_to_bfloat16_unboxed"
[@@noalloc]
(** One-step f64 -> bfloat16, as {!double_to_fp8} is for e5m2 and for the same reason
    (gh-ocannl-2075): the host's narrowing, and the C backends' [Double_prec] sources'. *)

external round_to_half : (float[@unboxed]) -> (float[@unboxed])
  = "arrayjit_round_to_half" "arrayjit_round_to_half_unboxed"
[@@noalloc]
(** [round_to_half x] is the half nearest [x], rounded once from f64 (gh-ocannl-2075), as the double
    it exactly is. A half bigarray stores it unchanged, where storing [x] itself would narrow
    through f32 (OCaml's own float16 conversion), double-rounding [x] if it sits just off an f32
    tie. *)

val round_to_prec : prec -> float -> float
(** The value [c] holds at a narrow float precision, as the exact double it is: the host's own
    narrowing, the one a materialized node's writers apply, rounding to nearest-even with
    infinities, NaN and the sign of zero kept and an overflow narrowing to infinity. The identity at
    every other precision: a wide float literal is rounded by the dialect's own parse, and an
    integer one is the integer refusal's (gh-ocannl-2085). Read by the simplifier's closing walk,
    which gives a constant its slot's value (gh-ocannl-2046). Each format narrows in one step from
    f64, as the host writers and the C backends' [Double_prec] sources do (gh-ocannl-648,
    gh-ocannl-2075). *)

external copy_with_padding_c :
  ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t ->
  ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t ->
  axis_padding array ->
  unit = "arrayjit_copy_with_padding"

external threefry4x32_crypto : int array -> int array -> int array
  = "arrayjit_threefry4x32_crypto_ocaml"
(** Threefry4x32 PRNG - 20 round cryptographic version *)

external threefry4x32_light : int array -> int array -> int array
  = "arrayjit_threefry4x32_light_ocaml"
(** Threefry4x32 PRNG - 2 round light version *)

external threefry4x32 : int array -> int array -> int array = "arrayjit_threefry4x32_ocaml"
(** Threefry4x32 PRNG - default version *)

external uint4x32_to_single_uniform : int array -> float
  = "arrayjit_uint4x32_to_single_uniform_ocaml"
(** Conversion from uint4x32 to various uniform distributions *)

external uint4x32_to_double_uniform : int array -> float
  = "arrayjit_uint4x32_to_double_uniform_ocaml"

external uint4x32_to_int32_uniform : int array -> int = "arrayjit_uint4x32_to_int32_uniform_ocaml"
external uint4x32_to_int64_uniform : int array -> int64 = "arrayjit_uint4x32_to_int64_uniform_ocaml"
external uint4x32_to_uint32_uniform : int array -> int = "arrayjit_uint4x32_to_uint32_uniform_ocaml"

external uint4x32_to_uint64_uniform : int array -> int64
  = "arrayjit_uint4x32_to_uint64_uniform_ocaml"

external uint4x32_to_byte_uniform : int array -> int = "arrayjit_uint4x32_to_byte_uniform_ocaml"
external uint4x32_to_uint16_uniform : int array -> int = "arrayjit_uint4x32_to_uint16_uniform_ocaml"

external uint4x32_to_bfloat16_uniform : int array -> int
  = "arrayjit_uint4x32_to_bfloat16_uniform_ocaml"

external uint4x32_to_half_uniform : int array -> int = "arrayjit_uint4x32_to_half_uniform_ocaml"
external uint4x32_to_fp8_uniform : int array -> int = "arrayjit_uint4x32_to_fp8_uniform_ocaml"

external single_to_uint4x32 : float -> int array = "arrayjit_single_to_uint4x32_ocaml"
(** Conversion to uint4x32 from various types *)

external double_to_uint4x32 : float -> int array = "arrayjit_double_to_uint4x32_ocaml"
external int32_to_uint4x32 : int -> int array = "arrayjit_int32_to_uint4x32_ocaml"
external int64_to_uint4x32 : int64 -> int array = "arrayjit_int64_to_uint4x32_ocaml"
external uint32_to_uint4x32 : int -> int array = "arrayjit_uint32_to_uint4x32_ocaml"
external uint64_to_uint4x32 : int64 -> int array = "arrayjit_uint64_to_uint4x32_ocaml"
external byte_to_uint4x32 : int -> int array = "arrayjit_byte_to_uint4x32_ocaml"
external uint16_to_uint4x32 : int -> int array = "arrayjit_uint16_to_uint4x32_ocaml"
external bfloat16_to_uint4x32 : int -> int array = "arrayjit_bfloat16_to_uint4x32_ocaml"
external half_to_uint4x32 : int -> int array = "arrayjit_half_to_uint4x32_ocaml"
external fp8_to_uint4x32 : int -> int array = "arrayjit_fp8_to_uint4x32_ocaml"

(** {2 *** Precision homogeneity classification ***} *)

val is_homogeneous_prec_unop : unop -> bool
(** Returns true if the unary operation is homogeneous in precision, meaning its argument should be
    converted to the result precision. *)

val is_homogeneous_prec_vec_unop : vec_unop -> bool
(** Returns true if the vec_unop operation is homogeneous in precision, meaning its argument should
    be converted to the result precision. *)

val is_homogeneous_prec_binop : binop -> bool
(** Returns true if the binary operation is homogeneous in precision, meaning its arguments should
    be converted to the result precision. *)

val is_homogeneous_prec_ternop : ternop -> bool
(** Returns true if the ternary operation is homogeneous in precision, meaning its arguments should
    be converted to the result precision. *)

(** {2 *** Float-valued subexpressions at an integer precision (gh-ocannl-1785) ***} *)

(** What an operator yields when it is evaluated at an integer compute precision, by which the
    renderer ([C_syntax]) and the simplifier ([Low_level.float_valued], the classification's one
    reader over expression trees) agree on the rule: a float-valued subexpression is computed in
    float -- through the operators that follow their operands, as C's usual arithmetic conversions
    do -- and converted to the integer precision once, at the store or scope holding it, or at an
    operand of an [Integer_only] operator.

    - [Real_valued]: a math function with no integer meaning; computed in float whatever its
      operand.
    - [Follows_operands]: float-valued exactly when one of its value operands is.
    - [Truth]: a comparison or logical connective; with a float-valued operand it compares in float,
      and its 0/1 result is an integer.
    - [Integer_only]: its integer spelling takes integers only ([Mod]'s [%]); a float-valued operand
      converts at the operand.
    - [Projection]: the selected operand itself ({!val-binop_conditionality}).
    - [Integer_table]: rendered by the integer table as it stands, never float-valued: the
      heterogeneous RNG operators, and the operators refused at an integer precision ([FMA],
      [ToPowOf]) -- an integer power is a meaning of its own, refused identically on every backend.
*)
type integer_valuation =
  | Real_valued
  | Follows_operands
  | Truth
  | Integer_only
  | Projection
  | Integer_table
[@@deriving sexp_of, equal]

val unop_integer_valuation : unop -> integer_valuation
val binop_integer_valuation : binop -> integer_valuation

val ternop_integer_valuation : ternop -> integer_valuation
(** [Where] follows its two arms; its condition keeps its own precision and type, as in C. *)

val neutral_is_identity : prec -> binop -> operand:op -> bool
(** [neutral_is_identity prec accum ~operand]: is [neutral accum e = e] at [prec], for
    [neutral = neutral_elem_at prec accum] and every value [e] of the operator [operand]? Where it
    is, an initializing accumulation that writes a cell once may store [e] itself
    ({!Projection_nests.accumulate}).

    {!neutral_elem} promises an identity on one side only: [Sub], [Div] and [ToPowOf] have theirs on
    the right, and [0 - e], [1 / e] and [1 ** e] are not [e]. [Or] and [And] return a truth value,
    so they keep [e] only where it is one already, which {!integer_valuation} says of [operand].

    [e] is the operator's result before the store converts it to [prec]. At an integer precision
    [Max] and [Min] start from the end of the slot's range, so they clamp an [e] outside it, which
    the conversion would wrap: they keep [e] only where it cannot be outside. A [Real_valued]
    operator's result can, and so can one computed in C's [int] ({!promoted_to_int}). The other
    accumulations give the same converted value with or without their neutral element.

    Equality is of numbers. The two exceptions are accepted, as a store is what the library's sums
    and maxima compile to: a stored [-0.] stays [-0.], where [0. +. -0.] is [+0.], and a stored NaN
    stays NaN, where a backend's [fmax]/[fmin] may return the infinity. *)
