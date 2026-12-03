open Base
(** Operation types shared by all backends; and precision types. *)

module Lazy = Utils.Lazy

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

let byte = Byte_prec Byte
let uint16 = Uint16_prec Uint16
let int32 = Int32_prec Int32
let uint32 = Uint32_prec Uint32
let int64 = Int64_prec Int64
let uint64 = Uint64_prec Uint64
let uint4x32 = Uint4x32_prec Uint4x32
let half = Half_prec Half
let bfloat16 = Bfloat16_prec Bfloat16
let fp8 = Fp8_prec Fp8
let single = Single_prec Single
let double = Double_prec Double

(** Canonical witnesses for every precision, including [Void_prec]. [prec] carries GADT witnesses,
    so its enumeration cannot use [@@deriving enumerate]. Keep the exhaustive sentinel beside this
    list: a new constructor requires an explicit enumeration decision here. *)
let all_precs =
  [
    Void_prec;
    byte;
    uint16;
    int32;
    uint32;
    int64;
    uint64;
    uint4x32;
    half;
    bfloat16;
    fp8;
    single;
    double;
  ]

let _all_precs_is_complete : prec -> unit = function
  | Void_prec | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
  | Uint64_prec _ | Uint4x32_prec _ | Half_prec _ | Bfloat16_prec _ | Fp8_prec _ | Single_prec _
  | Double_prec _ ->
      ()

(** Families describe arithmetic, not the Bigarray representation: bf16 and fp8 are floats despite
    integer storage witnesses. [Uint4x32_prec] is packed RNG state, not a scalar integer;
    [Void_prec] represents no value and belongs to neither arithmetic family. *)
type prec_family = No_value | Scalar_integer | Packed_integer | Scalar_float

let prec_family = function
  | Void_prec -> No_value
  | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _ ->
      Scalar_integer
  | Uint4x32_prec _ -> Packed_integer
  | Half_prec _ | Bfloat16_prec _ | Fp8_prec _ | Single_prec _ | Double_prec _ -> Scalar_float

(** Scalar integer arithmetic only; excludes packed [uint4x32] and [Void_prec]. *)
let is_integer prec = match prec_family prec with Scalar_integer -> true | _ -> false

(** What the [debug_fill_fresh_outputs] key writes into a cell of a fresh output stored at [prec]
    (gh-ocannl-1873), as the [float] host writers take it: NaN for a float storage, because a read
    of it survives every later reduction visibly, and for an integer storage, which has no NaN, the
    alternating byte pattern [0xA5] across its width, rounded to a [float] for the 64-bit ones: far
    from any index or count a kernel computes, and readable as a pattern in a dump. [None] for the
    packed RNG state and [Void_prec], which hold no scalar value. *)
let debug_fill_value = function
  | Void_prec | Uint4x32_prec _ -> None
  | Half_prec _ | Bfloat16_prec _ | Fp8_prec _ | Single_prec _ | Double_prec _ -> Some Float.nan
  | Byte_prec _ -> Some 0xA5p0
  | Uint16_prec _ -> Some 0xA5A5p0
  | Int32_prec _ -> Some (-0x5A5A5A5Bp0)
  | Uint32_prec _ -> Some 0xA5A5A5A5p0
  | Int64_prec _ -> Some (-0x5A5A5A5A5A5A5A5Bp0)
  | Uint64_prec _ -> Some 0xA5A5A5A5A5A5A5A5p0

let is_float prec = match prec_family prec with Scalar_float -> true | _ -> false

(** Scalar arithmetic formats, including integer and floating-point formats. *)
let scalar_precs = List.filter all_precs ~f:(fun prec -> is_integer prec || is_float prec)

let integer_precs = List.filter scalar_precs ~f:is_integer
let float_precs = List.filter scalar_precs ~f:is_float

(** All storage-bearing formats, including packed RNG state; [Void_prec] is excluded. Backend
    rendering sweeps use this set even though individual operators can reject particular pairs. *)
let storage_precs =
  List.filter all_precs ~f:(fun prec -> match prec_family prec with No_value -> false | _ -> true)

(** Returns the precision to use for indexing arithmetic: {b signed} int32, or int64 under the
    [large_models] setting (docs/design/signed-index-precision.md). Signedness makes machine index
    arithmetic agree with mathematical integers (no wrap traps for negative intermediates such as
    convolution [offset = -padding] forms), and is friendlier to C compilers than defined-wrap
    unsigned. Unsigned precisions remain for {e data} domains only (uint4x32 RNG state, uint8/uint32
    stored values such as class IDs). Int32 overflow is excluded by contract, not by widening: every
    per-node (padded) element count must fit int32 unless 64-bit indices are in use -- enforced once
    per node by {!Tnode.create} forcing dims. [large_models] still selects the 64-bit width here
    pending the tnode-granular, interval-driven codegen resolution (which also needs a separate
    resolution for the Metal pool-slot width before the flag can be retired). *)
let index_prec () = if Utils.settings.large_models then int64 else int32

let is_up_to_fp16 = function
  | Half_prec _ | Byte_prec _ | Fp8_prec _ -> true
  | _ (* includes Bfloat16_prec *) -> false

(** The floating-point formats narrower than f32: the ones a CPU has no arithmetic for, so that
    every operator over them is a widen/op/narrow round-trip through f32 (gh-ocannl-517). Integer
    precisions are excluded — their arithmetic is native at every width. *)
let is_narrow_float = function Half_prec _ | Bfloat16_prec _ | Fp8_prec _ -> true | _ -> false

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
    model at f16 — fail during lowering, on every backend. NaN is likewise out of scope, by the
    comparison below being false for it. *)
let exceeds_fp16_cutoff c =
  match Utils.settings.check_half_prec_constants_cutoff with
  | None -> false
  | Some cutoff -> Float.(is_finite c && abs c >= cutoff)

let sexp_of_prec = function
  | Void_prec -> Sexp.Atom "Void_prec"
  | Byte_prec _ -> Sexp.Atom "Byte_prec"
  | Uint16_prec _ -> Sexp.Atom "Uint16_prec"
  | Int32_prec _ -> Sexp.Atom "Int32_prec"
  | Uint32_prec _ -> Sexp.Atom "Uint32_prec"
  | Int64_prec _ -> Sexp.Atom "Int64_prec"
  | Uint64_prec _ -> Sexp.Atom "Uint64_prec"
  | Uint4x32_prec _ -> Sexp.Atom "Uint4x32_prec"
  | Half_prec _ -> Sexp.Atom "Half_prec"
  | Bfloat16_prec _ -> Sexp.Atom "Bfloat16_prec"
  | Fp8_prec _ -> Sexp.Atom "Fp8_prec"
  | Single_prec _ -> Sexp.Atom "Single_prec"
  | Double_prec _ -> Sexp.Atom "Double_prec"

let prec_of_sexp = function
  | Sexp.Atom "Void_prec" -> Void_prec
  | Sexp.Atom "Byte_prec" -> byte
  | Sexp.Atom "Uint16_prec" -> uint16
  | Sexp.Atom "Int32_prec" -> int32
  | Sexp.Atom "Uint32_prec" -> uint32
  | Sexp.Atom "Int64_prec" -> int64
  | Sexp.Atom "Uint64_prec" -> uint64
  | Sexp.Atom "Uint4x32_prec" -> uint4x32
  | Sexp.Atom "Half_prec" -> half
  | Sexp.Atom "Bfloat16_prec" -> bfloat16
  | Sexp.Atom "Fp8_prec" -> fp8
  | Sexp.Atom "Single_prec" -> single
  | Sexp.Atom "Double_prec" -> double
  | Sexp.List _ -> invalid_arg "prec_of_sexp: expected atom, found list"
  | Sexp.Atom s -> invalid_arg @@ "prec_of_sexp: unknown precision " ^ s

let precision_to_string (type ocaml elt_t) (prec : (ocaml, elt_t) precision) =
  match prec with
  | Byte -> "byte"
  | Uint16 -> "uint16"
  | Int32 -> "int32"
  | Uint32 -> "uint32"
  | Int64 -> "int64"
  | Uint64 -> "uint64"
  | Uint4x32 -> "uint4x32"
  | Half -> "half"
  | Bfloat16 -> "bfloat16"
  | Fp8 -> "fp8"
  | Single -> "single"
  | Double -> "double"

let prec_string = function
  | Void_prec -> "void"
  | Byte_prec _ -> "byte"
  | Uint16_prec _ -> "uint16"
  | Int32_prec _ -> "int32"
  | Uint32_prec _ -> "uint32"
  | Int64_prec _ -> "int64"
  | Uint64_prec _ -> "uint64"
  | Uint4x32_prec _ -> "uint4x32"
  | Half_prec _ -> "half"
  | Bfloat16_prec _ -> "bfloat16"
  | Fp8_prec _ -> "fp8"
  | Single_prec _ -> "single"
  | Double_prec _ -> "double"

let prec_of_string s = prec_of_sexp (Sexp.Atom (String.(capitalize @@ lowercase s) ^ "_prec"))

let equal_prec p1 p2 =
  match (p1, p2) with
  | Void_prec, Void_prec -> true
  | Byte_prec _, Byte_prec _ -> true
  | Uint16_prec _, Uint16_prec _ -> true
  | Int32_prec _, Int32_prec _ -> true
  | Uint32_prec _, Uint32_prec _ -> true
  | Int64_prec _, Int64_prec _ -> true
  | Uint64_prec _, Uint64_prec _ -> true
  | Uint4x32_prec _, Uint4x32_prec _ -> true
  | Half_prec _, Half_prec _ -> true
  | Bfloat16_prec _, Bfloat16_prec _ -> true
  | Fp8_prec _, Fp8_prec _ -> true
  | Single_prec _, Single_prec _ -> true
  | Double_prec _, Double_prec _ -> true
  | Void_prec, _
  | Byte_prec _, _
  | Uint16_prec _, _
  | Int32_prec _, _
  | Uint32_prec _, _
  | Int64_prec _, _
  | Uint64_prec _, _
  | Uint4x32_prec _, _
  | Half_prec _, _
  | Bfloat16_prec _, _
  | Fp8_prec _, _
  | Single_prec _, _
  | Double_prec _, _ ->
      false

(** Strict exact-integer cutoff: [2^53]. *)
let exact_int_cutoff = 9007199254740992.0

(** The largest magnitude up to which a float precision represents every integer exactly. bfloat16
    has 7 mantissa bits, hence 256 -- not fp16's 2048 (witness: 257 is unrepresentable in bfloat16).
    fp8 is conservatively 8 (covers both e4m3 and e5m2). *)
let float_exact_int_limit = function
  | Fp8_prec _ -> Some 8.
  | Bfloat16_prec _ -> Some 256.
  | Half_prec _ -> Some 2048.
  | Single_prec _ -> Some 16777216.
  | Double_prec _ -> Some exact_int_cutoff
  | Void_prec | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
  | Uint64_prec _ | Uint4x32_prec _ ->
      None

(** The endpoints of a scalar integer precision, as floats. The int64 and uint64 upper endpoints
    round outward: 2^63 - 1 and 2^64 - 1 are not floats. *)
let integer_range = function
  | Byte_prec _ -> Some (0., 255.)
  | Uint16_prec _ -> Some (0., 65535.)
  | Int32_prec _ -> Some (-2147483648., 2147483647.)
  | Uint32_prec _ -> Some (0., 4294967295.)
  | Int64_prec _ -> Some (-9.2233720368547758e18, 9.2233720368547758e18)
  | Uint64_prec _ -> Some (0., 1.8446744073709552e19)
  | Void_prec | Uint4x32_prec _ | Fp8_prec _ | Half_prec _ | Bfloat16_prec _ | Single_prec _
  | Double_prec _ ->
      None

(** Whether [c] is an integral value within [prec]'s exact integer range. Unlike
    [integer_leaf_holds], this imposes no bound for proving the exactness of a floating-point fold.
    The 64-bit upper endpoints in [integer_range] round outward and must be excluded. *)
let integer_value_fits prec c =
  Float.is_integer c
  &&
  match integer_range prec with
  | None -> false
  | Some (lo, hi) -> (
      Float.(lo <= c)
      && match prec with Int64_prec _ | Uint64_prec _ -> Float.(c < hi) | _ -> Float.(c <= hi))

(** Whether C's conversion of the floating constant [c] to the scalar integer precision [prec] is
    defined: [c] is finite and its truncation toward zero fits [prec]'s range, so byte [255.75]
    converts to 255 and unsigned [-0.75] to 0, while [300.], [-1.] at an unsigned precision, either
    infinity and NaN do not (C11 6.3.1.4: the behaviour is undefined, and clang drops the store,
    gh-ocannl-2085). False at every precision that is not a scalar integer one. *)
let integer_constant_converts prec c =
  Float.is_finite c && integer_value_fits prec (Float.round_towards_zero c)

(** Whether C's integer promotion evaluates an operator at this precision in [int], so that its
    result can leave the precision's range before anything converts it back (gh-ocannl-1884). Every
    backend's dialect promotes as C does, with a 32-bit [int]. *)
let promoted_to_int = function Byte_prec _ | Uint16_prec _ -> true | _ -> false

(** The precision an operator evaluated at [prec] computes its result in: [int32] where
    {!promoted_to_int}, otherwise [prec]. A leaf, by contrast, is converted to [prec] itself. *)
let operator_prec prec = if promoted_to_int prec then int32 else prec

(** Whether the float [c] renders as a leaf of integer precision [prec] with its value unchanged:
    integral, in [prec]'s own range, and below {!exact_int_cutoff}. An operator can leave that range
    where a leaf cannot, since {!operator_prec} is wider at byte and uint16, and unsigned arithmetic
    wraps (gh-ocannl-2018). For [Add], [Sub] and [Mul] over integral doubles this is also the proof
    that double arithmetic computed [c] exactly: rounding is monotonic, so a true result at or past
    the cutoff rounds to at or past it, which also keeps the outward-rounded 64-bit endpoints of
    {!integer_range} out of the question. *)
let integer_leaf_holds prec c = Float.(abs c < exact_int_cutoff) && integer_value_fits prec c

(** Whether every value of precision [from] converts to [to_] exactly, so that a conversion through
    [to_] is the identity on it: equal precisions; a float widening (fp8 into any wider float --
    both e4m3 and e5m2 fit half's and bfloat16's exponent ranges and significands -- half or
    bfloat16 into single or double, single into double); an integer precision into one whose range
    holds its range; or an integer precision into a float that represents its whole range exactly
    ({!float_exact_int_limit}), the case gh-ocannl-1884 added: byte into bfloat16, uint16 into
    single, int32 into double, but neither uint16 into half nor uint32 into single. *)
let widens_exactly ~from ~to_ =
  match (from, to_) with
  | _ when equal_prec from to_ -> true
  | Fp8_prec _, (Half_prec _ | Bfloat16_prec _ | Single_prec _ | Double_prec _)
  | (Half_prec _ | Bfloat16_prec _), (Single_prec _ | Double_prec _)
  | Single_prec _, Double_prec _ ->
      true
  | _ -> (
      match (integer_range from, integer_range to_, float_exact_int_limit to_) with
      | Some (lo, hi), Some (lo', hi'), _ -> Float.(lo >= lo' && hi <= hi')
      | Some (lo, hi), None, Some limit -> Float.(max (abs lo) hi <= limit)
      | _ -> false)

let compare_prec p1 p2 =
  match (p1, p2) with
  | Void_prec, Void_prec -> 0
  | Byte_prec _, Byte_prec _ -> 0
  | Uint16_prec _, Uint16_prec _ -> 0
  | Int32_prec _, Int32_prec _ -> 0
  | Uint32_prec _, Uint32_prec _ -> 0
  | Int64_prec _, Int64_prec _ -> 0
  | Uint64_prec _, Uint64_prec _ -> 0
  | Uint4x32_prec _, Uint4x32_prec _ -> 0
  | Half_prec _, Half_prec _ -> 0
  | Bfloat16_prec _, Bfloat16_prec _ -> 0
  | Fp8_prec _, Fp8_prec _ -> 0
  | Single_prec _, Single_prec _ -> 0
  | Double_prec _, Double_prec _ -> 0
  | Void_prec, _ -> -1
  | _, Void_prec -> 1
  | Byte_prec _, _ -> -1
  | _, Byte_prec _ -> 1
  | Uint16_prec _, _ -> -1
  | _, Uint16_prec _ -> 1
  | Int32_prec _, _ -> -1
  | _, Int32_prec _ -> 1
  | Uint32_prec _, _ -> -1
  | _, Uint32_prec _ -> 1
  | Int64_prec _, _ -> -1
  | _, Int64_prec _ -> 1
  | Uint64_prec _, _ -> -1
  | _, Uint64_prec _ -> 1
  | Uint4x32_prec _, _ -> -1
  | _, Uint4x32_prec _ -> 1
  | Half_prec _, _ -> -1
  | _, Half_prec _ -> 1
  | Bfloat16_prec _, _ -> -1
  | _, Bfloat16_prec _ -> 1
  | Fp8_prec _, _ -> -1
  | _, Fp8_prec _ -> 1
  | Single_prec _, _ -> -1
  | _, Single_prec _ -> 1

let prec_in_bytes = function
  | Void_prec -> 0
  | Byte_prec _ -> 1
  | Uint16_prec _ -> 2
  | Int32_prec _ -> 4
  | Uint32_prec _ -> 4
  | Int64_prec _ -> 8
  | Uint64_prec _ -> 8
  | Uint4x32_prec _ -> 16
  | Half_prec _ -> 2
  | Bfloat16_prec _ -> 2
  | Fp8_prec _ -> 1
  | Single_prec _ -> 4
  | Double_prec _ -> 8

(** The significand width of a floating-point precision, the implicit leading bit included: a format
    with [p] such bits holds every integer up to [2^p] exactly. 53 for double, 24 for single, 11 for
    half, 8 for bfloat16 and 3 for fp8 (e5m2: two stored mantissa bits). The one table behind
    exactness bounds such as [schedule_bench]'s and the tests' [Ll_test.exact_partials ~sig_bits]
    (gh-ocannl-1741). Raises [Invalid_argument] on a non-float precision, which has no significand.
*)
let significand_bits = function
  | Double_prec _ -> 53
  | Single_prec _ -> 24
  | Half_prec _ -> 11
  | Bfloat16_prec _ -> 8
  | Fp8_prec _ -> 3
  | ( Void_prec | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
    | Uint64_prec _ | Uint4x32_prec _ ) as prec ->
      invalid_arg ("Ops.significand_bits: not a floating-point precision: " ^ prec_string prec)

(* Byte alignment of tensor buffers: pool bases and per-node offsets within multi-tenant pools. 32
   suffices for AVX/AVX2 and NEON vector loads; AVX-512 would need 64 — raise it here
   (gh-ocannl-164; every consumer parameterizes on this constant, nothing hardcodes 32). *)
let buffer_alignment = 32

(** Prefer precision which is more likely to remain functional in the resulting computations.
    uint4x32 always dominates, because operations that work on uint4x32 do not support other
    precisions. Otherwise, fractional number precisions dominate; within them, larger dynamic range
    precisions dominate. *)
let promote_prec p1 p2 =
  match (p1, p2) with
  | Uint4x32_prec _, _ -> p1
  | _, Uint4x32_prec _ -> p2
  | Double_prec _, _ -> p1
  | _, Double_prec _ -> p2
  | Single_prec _, _ -> p1
  | _, Single_prec _ -> p2
  | Bfloat16_prec _, _ -> p1
  | _, Bfloat16_prec _ -> p2
  | Half_prec _, _ -> p1
  | _, Half_prec _ -> p2
  | Fp8_prec _, _ -> p1
  | _, Fp8_prec _ -> p2
  | Uint64_prec _, _ -> p1
  | _, Uint64_prec _ -> p2
  | Int64_prec _, _ -> p1
  | _, Int64_prec _ -> p2
  | Uint32_prec _, _ -> p1
  | _, Uint32_prec _ -> p2
  | Int32_prec _, _ -> p1
  | _, Int32_prec _ -> p2
  | Uint16_prec _, _ -> p1
  | _, Uint16_prec _ -> p2
  | Byte_prec _, _ -> p1
  | _, Byte_prec _ -> p2
  | Void_prec, Void_prec -> Void_prec

let pack_prec (type ocaml elt_t) (prec : (ocaml, elt_t) precision) =
  match prec with
  | Byte -> byte
  | Uint16 -> uint16
  | Int32 -> int32
  | Uint32 -> uint32
  | Int64 -> int64
  | Uint64 -> uint64
  | Uint4x32 -> uint4x32
  | Half -> half
  | Bfloat16 -> bfloat16
  | Fp8 -> fp8
  | Single -> single
  | Double -> double

type 'r apply_prec = { f : 'ocaml 'elt_t. ('ocaml, 'elt_t) precision -> 'r }

let apply_prec ?default { f } = function
  | Void_prec ->
      Option.value_or_thunk default ~default:(fun () -> invalid_arg "apply_prec: Void_prec")
  | Byte_prec Byte -> f Byte
  | Byte_prec Fp8 -> invalid_arg "apply_prec: Fp8 is not a valid Byte precision"
  | Byte_prec _ -> .
  | Uint16_prec Uint16 -> f Uint16
  | Uint16_prec Bfloat16 -> invalid_arg "apply_prec: Bfloat16 is not a valid Uint16 precision"
  | Uint16_prec _ -> .
  | Int32_prec Int32 -> f Int32
  | Int32_prec Uint32 -> invalid_arg "apply_prec: Uint32 is not a valid Int32 precision"
  | Int32_prec _ -> .
  | Uint32_prec Uint32 -> f Uint32
  | Uint32_prec Int32 -> invalid_arg "apply_prec: Int32 is not a valid Uint32 precision"
  | Uint32_prec _ -> .
  | Int64_prec Int64 -> f Int64
  | Int64_prec Uint64 -> invalid_arg "apply_prec: Uint64 is not a valid Int64 precision"
  | Int64_prec _ -> .
  | Uint64_prec Uint64 -> f Uint64
  | Uint64_prec Int64 -> invalid_arg "apply_prec: Int64 is not a valid Uint64 precision"
  | Uint64_prec _ -> .
  | Half_prec Half -> f Half
  | Half_prec _ -> .
  | Bfloat16_prec Bfloat16 -> f Bfloat16
  | Bfloat16_prec Uint16 -> invalid_arg "apply_prec: Uint16 is not a valid Bfloat16 precision"
  | Bfloat16_prec _ -> .
  | Fp8_prec Fp8 -> f Fp8
  | Fp8_prec Byte -> invalid_arg "apply_prec: Byte is not a valid Fp8 precision"
  | Fp8_prec _ -> .
  | Single_prec Single -> f Single
  | Single_prec _ -> .
  | Double_prec Double -> f Double
  | Double_prec _ -> .
  | Uint4x32_prec Uint4x32 -> f Uint4x32
  | Uint4x32_prec _ -> .

let c_typ_of_prec = function
  | Byte_prec _ -> "unsigned char"
  | Uint16_prec _ -> "unsigned short"
  | Int32_prec _ -> "int"
  | Uint32_prec _ -> "uint32_t"
  | Int64_prec _ -> "long long"
  | Uint64_prec _ -> "uint64_t"
  | Uint4x32_prec _ -> "uint4x32_t" (* Note that both CUDA and Metal usa a native type uint4 here *)
  | Half_prec _ -> "HALF_T"
  | Bfloat16_prec _ -> "unsigned short" (* Bfloat16 represented as uint16 *)
  | Fp8_prec _ -> "unsigned char" (* FP8 represented as uint8 *)
  | Single_prec _ -> "float"
  | Double_prec _ -> "double"
  | Void_prec -> "void"

(* Number of lanes a [vec_unop] application computes: the full 128-bit block width at the given
   result precision. A [Set_from_vec] may store fewer lanes (a peeled tail store), but the vector
   temporary always has the full width. *)
let vec_unop_lanes prec =
  match prec with
  | Void_prec -> invalid_arg "Ops.vec_unop_lanes: void precision"
  | _ -> 16 / prec_in_bytes prec

let c_vec_typ_of_prec ~length prec =
  match (prec, length) with
  | Single_prec _, 4 -> "float4_t"
  | Double_prec _, 2 -> "double2_t"
  | Int32_prec _, 4 -> "int32x4_t"
  | Uint32_prec _, 4 -> "uint32x4_t"
  | Int64_prec _, 2 -> "int64x2_t"
  | Uint64_prec _, 2 -> "uint64x2_t"
  | (Byte_prec _ | Fp8_prec _), 16 -> "int8x16_t"
  | (Uint16_prec _ | Bfloat16_prec _), 8 -> "uint16x8_t"
  | Half_prec _, 8 -> "half8_t"
  | _, 1 -> c_typ_of_prec prec
  | _ -> invalid_arg "Ops.c_vec_typ_of_prec: invalid combination"

let hum_typ_of_prec = function
  | Byte_prec _ -> "byte"
  | Uint16_prec _ -> "uint16"
  | Int32_prec _ -> "int32"
  | Uint32_prec _ -> "uint32"
  | Int64_prec _ -> "int64"
  | Uint64_prec _ -> "uint64"
  | Uint4x32_prec _ -> "uint4x32"
  | Half_prec _ -> "half"
  | Bfloat16_prec _ -> "bfloat16"
  | Fp8_prec _ -> "fp8"
  | Single_prec _ -> "float"
  | Double_prec _ -> "double"
  | Void_prec -> "void"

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
  (* Waiting till we have a use-case to see how to sensibly introduce bitwise operations. *)
  (* | Shl *)
  (* | Shr *)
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
  | Round_prec
      (** [Unop (Round_prec, (v, t))]: the value of [v] rounded to precision [t], in one step from
          where [v] stands, whatever precision the slot reading it computes at (gh-ocannl-1975).
          IR-internal: {!Low_level.simplify_llc} mints it from a narrowing read
          ({!Low_level.narrowing_read}), so the read stays an expression the schedule and the
          vectorizer can see, and the rounding stays required however the backend computes. It is
          not exposed in the user-facing syntaxes. Heterogeneous, and the target is the operand's
          annotation: nothing may narrow, widen or re-annotate that slot. Its table spelling is the
          identity because at [t] there is nothing left to do; the conversion from [t] to the slot
          is the renderers' own arm, which is why no renderer reaches the table for it. *)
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
      [binop_syntax] / [ternop_syntax], plus {!C_syntax.pp_scalar}, which emits a projection's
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
          {!Metal_backend}'s [ternop_syntax]). *)
[@@deriving sexp_of]

let binop_conditionality = function
  | Arg1 -> Only_first
  | Arg2 -> Only_second
  | Relu_gate | Satur01_gate | Or | And -> Gated_second
  | Add | Sub | Mul | Div | ToPowOf | Max | Min | Mod | Cmplt | Cmple | Cmpeq | Cmpne
  | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane (* | Shl | Shr *) ->
      Both_operands

let ternop_conditionality = function Where -> Cond_and_one_arm | FMA | Mul3 -> All_three

(** Either the left-neutral or right-neutral element of the operation. Unspecified if the operation
    does not have a neutral element.

    [Add]'s is [+0.], deliberately not IEEE's additive identity [-0.] (gh-ocannl-1457): two zeros
    sum to [-0] only when both are [-0], so a [+0] start makes every all-zero sum [+0] on every
    schedule, while zero-fringe padding, tensor-core K-padding and split partials add [+0] terms
    that a [-0] start would make the sign depend on. The decision record:
    docs/agent-notes/backend-precision-and-simd.md, pinned by [test/operations/sum_signed_zero]. *)
let neutral_elem = function
  | Add -> 0.
  | Sub -> 0.
  | Mul -> 1.
  | Div -> 1.
  | ToPowOf -> 1.
  | Relu_gate -> 1.
  | Satur01_gate -> 0.5
  | Max -> Float.neg_infinity
  | Min -> Float.infinity
  | And -> 1.
  | Or -> 0.
  | Arg2 | Arg1 | Mod | Cmplt | Cmple | Cmpeq | Cmpne | Threefry4x32_crypto | Threefry4x32_light
  | Uint4x32_to_prec_uniform_lane (* | Shl | Shr *) ->
      0.

(** {!neutral_elem} as a slot of [prec] holds it, for lowering, where the node's precision is known.
    [neutral_elem] itself stays the operator's: shape inference reads the accumulation off it before
    any precision is settled, and a non-finite answer is what makes it clamp a padded window
    (gh-504).

    [Max]'s and [Min]'s infinities reach no integer slot: the conversion is undefined behaviour, and
    clang dropped the whole accumulation over it (gh-ocannl-2081). There the neutral element is the
    range's other end. [First c] is a [Constant], [Second bits] a [Constant_bits]: an upper bound
    above 2^24 goes as bits, since Metal has no [double] to read [2147483647.0] at and 2^63-1 and
    2^64-1 have none anywhere ([Uint64]'s bit pattern is [-1L]). *)
let neutral_elem_at prec op : (float, int64) Either.t =
  match (op, prec) with
  | Max, (Byte_prec _ | Uint16_prec _ | Uint32_prec _ | Uint64_prec _) -> First 0.
  | Max, Int32_prec _ -> First (-0x1p31)
  | Max, Int64_prec _ -> First (-0x1p63)
  | Min, Byte_prec _ -> First 255.
  | Min, Uint16_prec _ -> First 65535.
  | Min, Int32_prec _ -> Second 0x7FFF_FFFFL
  | Min, Uint32_prec _ -> Second 0xFFFF_FFFFL
  | Min, Int64_prec _ -> Second Int64.max_value
  | Min, Uint64_prec _ -> Second (-1L)
  | _ -> First (neutral_elem op)

let interpret_binop =
  (* Exact integral float exponents need no conversion to a machine int. Host interpretation uses
     f64 multiplication; lowering leaves integer powers for the target-precision codegen helper. *)
  let integer_power base exponent =
    let rec loop base magnitude result =
      if Float.(magnitude = 0.) then result
      else
        let result =
          if Float.(Stdlib.Float.rem magnitude 2. = 1.) then Float.(result * base) else result
        in
        let magnitude = Stdlib.Float.floor Float.(magnitude / 2.) in
        if Float.(magnitude = 0.) then result else loop Float.(base * base) magnitude result
    in
    let result = loop base (Float.abs exponent) 1. in
    if Float.(exponent < 0.) then Float.(1. / result) else result
  in
  fun op v1 v2 ->
    let open Float in
    match op with
    | Arg1 -> v1
    | Arg2 -> v2
    | Add -> v1 + v2
    | Sub -> v1 - v2
    | Mul -> v1 * v2
    | Div -> v1 / v2
    | ToPowOf when is_finite v2 && is_integer v2 -> integer_power v1 v2
    | ToPowOf -> v1 ** v2
    | Relu_gate -> if v1 > 0.0 then v2 else 0.0
    | Satur01_gate -> if v1 > 0.0 && v1 < 1.0 then v2 else 0.0
    | Max -> max v1 v2
    | Min -> min v1 v2
    (* What every backend computes: C's [fmod] on floats, and C's [%] on integers -- both truncate
       the quotient, so the remainder has the sign of [v1]. [Base]'s float [%] does not: it raises
       on a negative modulus and returns a nonnegative remainder (gh-ocannl-1684). *)
    | Mod -> Stdlib.Float.rem v1 v2
    | Cmplt -> if v1 < v2 then 1. else 0.
    | Cmple -> if v1 <= v2 then 1. else 0.
    | Cmpeq -> if v1 = v2 then 1. else 0.
    | Cmpne -> if v1 <> v2 then 1. else 0.
    (* | Shl -> v1 * (int_pow 2. @@ to_int v2) *)
    (* | Shr -> v1 / (int_pow 2. @@ to_int v2) *)
    | Or -> if v1 <> 0. || v2 <> 0. then 1. else 0.
    | And -> if v1 <> 0. && v2 <> 0. then 1. else 0.
    | Threefry4x32_crypto | Threefry4x32_light ->
        invalid_arg "Ops.interpret_binop: Threefry4x32 operations are outside the domain of float"
    | Uint4x32_to_prec_uniform_lane ->
        invalid_arg
          "Ops.interpret_binop: Uint4x32_to_prec_uniform_lane argument outside the domain of float"

(* Kept private so [dead_export_scan] sees no unreferenced public wrappers: [interpret_unop] is
   their sole consumer (gh-ocannl-2614). *)
let interpret_unop =
  let module Trig = struct
    external sin : (float[@unboxed]) -> (float[@unboxed])
      = "arrayjit_ocannl_sin_ocaml" "arrayjit_ocannl_sin_unboxed"
    [@@noalloc]

    external cos : (float[@unboxed]) -> (float[@unboxed])
      = "arrayjit_ocannl_cos_ocaml" "arrayjit_ocannl_cos_unboxed"
    [@@noalloc]
  end in
  fun op v ->
    let open Float in
    match op with
    | Identity -> v
    | Relu when v >= 0. -> v
    | Relu -> 0.
    | Satur01 when v <= 0. -> 0.
    | Satur01 when v >= 1. -> 1.
    | Satur01 -> v
    | Exp -> exp v
    | Log -> log v
    | Exp2 -> 2. ** v
    | Log2 -> log v / log 2.
    | Sin -> Trig.sin v
    | Cos -> Trig.cos v
    | Sqrt -> sqrt v
    | Recip -> 1. / v
    | Recip_sqrt -> 1. / sqrt v
    | Neg -> ~-.v
    | Trunc -> round_towards_zero v
    | Tanh_approx -> tanh v
    | Not -> if v = 0. then 1. else 0.
    | Round_prec ->
        (* The target precision is the operand's annotation, which this table never sees. *)
        invalid_arg "Ops.interpret_unop: Round_prec rounds to an annotation, outside this table"
    | Uint4x32_to_prec_uniform1 ->
        invalid_arg
          "Ops.interpret_unop: Uint4x32_to_prec_uniform1 argument outside the domain of float"

let interpret_ternop op v1 v2 v3 =
  let open Float in
  match op with
  | Where -> if v1 <> 0. then v2 else v3
  | FMA -> (v1 * v2) + v3
  | Mul3 -> v1 * v2 * v3

(** Note: currently the %cd syntax only supports infix binops as assignment ops. *)
let is_binop_infix _ = true

let is_binop_nice_infix = function
  | Arg1 | Arg2 | Relu_gate | Satur01_gate | Max | Min -> false
  | _ -> true

let binop_cd_syntax = function
  | Arg1 -> "-@>"
  | Arg2 -> "-/>"
  | Add -> "+"
  | Sub -> "-"
  | Mul -> "*"
  | Div -> "/"
  | ToPowOf -> "**"
  | Relu_gate -> "-?/"
  | Satur01_gate -> "-?^"
  | Cmplt -> "<"
  | Cmple -> "<="
  | Cmpeq -> "="
  | Cmpne -> "<>"
  | Or -> "||"
  | And -> "&&"
  | Mod -> "%"
  | Max -> "@^"
  | Min -> "@-"
  | Threefry4x32_crypto -> "^^^^"
  | Threefry4x32_light -> "^^"
  | Uint4x32_to_prec_uniform_lane -> "^^."
(* | Shl -> "lsl" *)
(* | Shr -> "lsr" *)

(** In the %cd syntax, we support uncurried notation for binary ops in addition to the infix
    notation. *)
let binop_cd_fallback_syntax = function
  | Arg1 -> "fst"
  | Arg2 -> "snd"
  | Add -> "add"
  | Sub -> "sub"
  | Mul -> "mul"
  | Div -> "div"
  | ToPowOf -> "pow"
  | Relu_gate -> "relu_gate"
  | Satur01_gate -> "sat01_gate"
  | Cmplt -> "lt"
  | Cmple -> "le"
  | Cmpeq -> "eq"
  | Cmpne -> "ne"
  | Or -> "or_"
  | And -> "and_"
  | Mod -> "mod_"
  | Max -> "max"
  | Min -> "min"
  | Threefry4x32_crypto -> "threefry4x32_crypto"
  | Threefry4x32_light -> "threefry4x32_light"
  | Uint4x32_to_prec_uniform_lane -> "uint4x32_to_prec_uniform_lane"

(* | Shl -> "shlf" *)
(* | Shr -> "shrf" *)

(* cc bridges narrow arithmetic through [single] before narrowing the result. Keep the literal in
   that arithmetic type too, including in the value-select blend. *)
let c_float_literal prec literal = match prec with Single_prec _ -> literal ^ "f" | _ -> literal

(* Both comparisons read the same value, and a nested condition appears in the emitted text once. *)
let c_sat01_gate_condition =
  ( "__extension__ ({ __auto_type ocannl_sat01_x__ = (",
    "); (ocannl_sat01_x__ > 0) & (ocannl_sat01_x__ < 1); })" )

let binop_c_syntax prec v =
  match (v, prec) with
  | Arg1, _ -> invalid_arg "Ops.binop_c_syntax: Arg1 is not an operator"
  | Arg2, _ -> invalid_arg "Ops.binop_c_syntax: Arg2 is not an operator"
  | _, Void_prec -> invalid_arg "Ops.binop_c_syntax: Void precision"
  | Add, _ -> ("(", " +", ")")
  | Sub, _ -> ("(", " -", ")")
  | Mul, _ -> ("(", " *", ")")
  | Div, _ -> ("(", " /", ")")
  | ToPowOf, Double_prec _ -> ("pow(", ",", ")")
  | ( ToPowOf,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.binop_c_syntax: ToPowOf not supported for integer precisions"
  | ToPowOf, _ -> ("powf(", ",", ")")
  | ( Relu_gate,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      ("(", " > 0 ?", " : 0)")
  | Relu_gate, _ ->
      let zero = c_float_literal prec "0.0" in
      ("(", " > " ^ zero ^ " ?", " : " ^ zero ^ ")")
  | Satur01_gate, _ ->
      let prefix, suffix = c_sat01_gate_condition in
      let zero = if is_integer prec then "0" else c_float_literal prec "0.0" in
      ("(" ^ prefix, suffix ^ " ?", " : " ^ zero ^ ")")
  (* An integer [Max]/[Min] compares in the operands' common type and is typed that ([Builtins_cc]'s
     [OCANNL_MAX]/[OCANNL_MIN], gh-ocannl-1883): [fmax] returned a [double], which [%] does not take
     and which rounds an int64 above 2^53. *)
  | Max, (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _)
    ->
      ("OCANNL_MAX(", ",", ")")
  | Min, (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _)
    ->
      ("OCANNL_MIN(", ",", ")")
  | Max, (Double_prec _ | Fp8_prec _) -> ("fmax(", ",", ")")
  | Max, _ -> ("fmaxf(", ",", ")")
  | Min, (Double_prec _ | Fp8_prec _) -> ("fmin(", ",", ")")
  | Min, _ -> ("fminf(", ",", ")")
  (* C's [%] takes integer operands only; a float remainder is [fmod], which truncates the quotient
     as [%] does on integers (gh-ocannl-1684). *)
  | Mod, Double_prec _ -> ("fmod(", ",", ")")
  | Mod, (Single_prec _ | Half_prec _ | Bfloat16_prec _ | Fp8_prec _) -> ("fmodf(", ",", ")")
  | Mod, _ -> ("(", " %", ")")
  | Cmplt, _ -> ("(", " <", ")")
  | Cmple, _ -> ("(", " <=", ")")
  | Cmpeq, _ -> ("(", " ==", ")")
  | Cmpne, _ -> ("(", " !=", ")")
  (* | Shl, Byte_prec _ -> ("(", " <<", ")") *)
  (* | Shl, _ -> ("((", ") * exp2(", "))") *)
  (* | Shr, Byte_prec _ -> ("(", " >>", ")") *)
  (* | Shr, _ -> ("((", ") / exp2(", "))") *)
  | Or, _ -> ("(", " ||", ")")
  | And, _ -> ("(", " &&", ")")
  | Threefry4x32_crypto, _ ->
      (* This corresponds to the pure C implementation in builtins.c. *)
      ("arrayjit_threefry4x32_crypto(", ",", ")")
  | Threefry4x32_light, _ -> ("arrayjit_threefry4x32_light(", ",", ")")
  | Uint4x32_to_prec_uniform_lane, Uint4x32_prec _ ->
      invalid_arg "Ops.binop_c_syntax: Uint4x32_to_prec_uniform_lane not supported for Uint4x32"
  | Uint4x32_to_prec_uniform_lane, _ ->
      ("uint4x32_to_" ^ prec_string prec ^ "_uniform_lane(", ",", ")")

let is_assign_op = function
  | Arg1 | Mod | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane
  (* | Shl | Shr *)
  | Cmplt | Cmple | Cmpeq | Cmpne ->
      false
  | Add | Sub | Mul | Div | ToPowOf | Relu_gate | Satur01_gate | Arg2 | Max | Min | Or | And -> true

let assign_op_cd_syntax ~initialize_neutral = function
  | Arg2 -> "=:"
  | Add when initialize_neutral -> "=:+"
  | Sub when initialize_neutral -> "=:-"
  | Mul when initialize_neutral -> "=:*"
  | Div when initialize_neutral -> "=:/"
  | ToPowOf when initialize_neutral -> "=:**"
  | Relu_gate when initialize_neutral -> "=:?/"
  | Satur01_gate when initialize_neutral -> "=:?^"
  | Or when initialize_neutral -> "=:||"
  | And when initialize_neutral -> "=:&&"
  | Max when initialize_neutral -> "=:@^"
  | Min when initialize_neutral -> "=:@-"
  | Add -> "=+"
  | Sub -> "=-"
  | Mul -> "=*"
  | Div -> "=/"
  | ToPowOf -> "=**"
  | Relu_gate -> "=?/"
  | Satur01_gate -> "=?^"
  | Max -> "=@^"
  | Min -> "=@-"
  | Or -> "=||"
  | And -> "=&&"
  | Arg1 | Mod | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane
  (* | Shl | Shr *)
  | Cmplt | Cmple | Cmpeq | Cmpne ->
      invalid_arg "Ops.assign_op_cd_syntax: not an assignment op"

(** Note: currently we do not support unary prefix symbols. *)
let unop_cd_syntax = function
  | Identity -> "id"
  | Relu -> "relu"
  | Satur01 -> "sat01"
  | Exp -> "exp"
  | Log -> "log"
  | Exp2 -> "exp2"
  | Log2 -> "log2"
  | Sin -> "sin"
  | Cos -> "cos"
  | Sqrt -> "sqrt"
  | Recip -> "recip"
  | Recip_sqrt -> "recip_sqrt"
  | Neg -> "neg"
  | Trunc -> "trunc"
  | Tanh_approx -> "tanh"
  | Not -> "not"
  | Round_prec -> "round_prec"
  | Uint4x32_to_prec_uniform1 -> "uint4x32_to_prec_uniform1"

let vec_unop_cd_syntax = function Uint4x32_to_prec_uniform -> "uint4x32_to_prec_uniform"

let unop_c_syntax prec op =
  let fmax () =
    (* See: https://en.cppreference.com/w/c/numeric/math/fmax option (4) *)
    match prec with
    | Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
    | Uint64_prec _ | Fp8_prec _ ->
        "fmax"
    | _ -> "fmaxf"
  in
  let fmin () =
    match prec with
    | Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
    | Uint64_prec _ | Fp8_prec _ ->
        "fmin"
    | _ -> "fminf"
  in
  match (op, prec) with
  | (Identity | Round_prec), _ -> ("", "")
  (* The integer arms are integer-typed (gh-ocannl-1883), through the common-type comparisons of the
     binary [Max]/[Min] arms; their operand is never float-valued (C_syntax's [integer_op]). *)
  | Relu, (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _)
    ->
      ("OCANNL_MAX(0, ", ")")
  | Relu, Fp8_prec _ -> ("fmax(0, ", ")")
  | Relu, _ -> (fmax () ^ "(0.0, ", ")")
  | ( Satur01,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("OCANNL_MAX(0, OCANNL_MIN(1, ", "))")
  | Satur01, Fp8_prec _ -> ("fmax(0, fmin(1, ", "))")
  | Satur01, _ -> (fmax () ^ "(0.0, " ^ fmin () ^ "(1.0, ", "))")
  | ( Exp,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("exp(", ")")
  | Exp, _ -> ("expf(", ")")
  | ( Log,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("log(", ")")
  | Log, _ -> ("logf(", ")")
  | ( Exp2,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("exp2(", ")")
  | Exp2, _ -> ("exp2f(", ")")
  | ( Log2,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("log2(", ")")
  | Log2, _ -> ("log2f(", ")")
  | ( Sin,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("sin(", ")")
  | Sin, _ -> ("sinf(", ")")
  | ( Cos,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("cos(", ")")
  | Cos, _ -> ("cosf(", ")")
  | ( Sqrt,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("sqrt(", ")")
  | Sqrt, _ -> ("sqrtf(", ")")
  | ( Recip,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.unop_c_syntax: Recip not supported for integer precisions"
  | Recip, _ -> ("(" ^ c_float_literal prec "1.0" ^ " / (", "))")
  | ( Recip_sqrt,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.unop_c_syntax: Recip_sqrt not supported for integer precisions"
  | Recip_sqrt, Double_prec _ -> ("(1.0 / sqrt(", "))")
  | Recip_sqrt, _ -> ("(" ^ c_float_literal prec "1.0" ^ " / sqrtf(", "))")
  | Neg, _ -> ("(-(", "))")
  | Trunc, Double_prec _ -> ("trunc(", ")")
  (* An integer operand is its own truncation: [truncf] returned a [float], which [%] does not take
     and which rounds an int32 above 2^24 (gh-ocannl-1883). A float-valued operand truncates at the
     float arm above (C_syntax's [integer_op]). *)
  | ( Trunc,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("(", ")")
  | Trunc, _ -> ("truncf(", ")")
  | ( Tanh_approx,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.unop_c_syntax: Tanh_approx not supported for integer precisions"
  | Tanh_approx, _ -> ("tanhf(", ")")
  (* An integer truth, as a comparison's is: [? 1.0 : 0.0] typed it [double], so [Not(a) / b] was a
     float division (gh-ocannl-1883). *)
  | Not, (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _)
    ->
      ("(", " == 0)")
  | Not, _ ->
      let zero = c_float_literal prec "0.0" and one = c_float_literal prec "1.0" in
      ("(", " == " ^ zero ^ " ? " ^ one ^ " : " ^ zero ^ ")")
  | Uint4x32_to_prec_uniform1, Uint4x32_prec _ ->
      invalid_arg "Ops.vec_unop_c_syntax: Uint4x32_to_prec_uniform1 not supported for Uint4x32"
  | Uint4x32_to_prec_uniform1, _ -> ("uint4x32_to_" ^ prec_string prec ^ "_uniform(", ")")

let vec_unop_c_syntax prec op =
  match (op, prec) with
  | Uint4x32_to_prec_uniform, Uint4x32_prec _ ->
      invalid_arg "Ops.vec_unop_c_syntax: Uint4x32_to_prec_uniform not supported for Uint4x32"
  | Uint4x32_to_prec_uniform, _ -> ("uint4x32_to_" ^ prec_string prec ^ "_uniform_vec(", ")")

(** In the %cd syntax, we use uncurried notation for ternary ops. *)
let ternop_cd_syntax = function Where -> "where" | FMA -> "fma" | Mul3 -> "mul3"

let ternop_c_syntax prec op =
  match (op, prec) with
  | ( Where,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      ("((", ") != 0 ? (", ") : (", "))")
  | Where, _ -> ("((", ") != 0.0 ? (", ") : (", "))")
  | ( FMA,
      ( Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
      | Uint64_prec _ | Fp8_prec _ ) ) ->
      ("fma(", ",", ",", ")")
  | FMA, _ -> ("fmaf(", ",", ",", ")")
  | Mul3, _ -> ("((", ") * (", ") * (", "))")

(** gh-ocannl-1785: what a plain conversion out of packed RNG state means -- nothing, on every
    backend. A [uint4x32] block holds 128 random bits; which of them make a scalar, and how, is what
    the uniform operators name ([Uint4x32_to_prec_uniform1], [Uint4x32_to_prec_uniform], and
    [Uint4x32_to_prec_uniform_lane], which names the lane). Metal used to read a plain conversion as
    the uniform one and CUDA/HIP as lane 0's bits; every backend's [convert_precision] now raises
    this one refusal instead. *)
let no_plain_uint4x32_conversion_message ~to_ =
  "no plain conversion from uint4x32 to " ^ prec_string to_
  ^ "; convert random bits with Uint4x32_to_prec_uniform1, Uint4x32_to_prec_uniform or \
     Uint4x32_to_prec_uniform_lane"

let no_plain_uint4x32_conversion ~to_ = invalid_arg (no_plain_uint4x32_conversion_message ~to_)

let c_convert_precision ~from ~to_ =
  match (from, to_) with
  | Double_prec _, Double_prec _
  | Single_prec _, Single_prec _
  | Half_prec _, Half_prec _
  | Byte_prec _, Byte_prec _
  | Uint16_prec _, Uint16_prec _
  | Int32_prec _, Int32_prec _
  | Uint32_prec _, Uint32_prec _
  | Int64_prec _, Int64_prec _
  | Uint64_prec _, Uint64_prec _
  | Uint4x32_prec _, Uint4x32_prec _
  | Bfloat16_prec _, Bfloat16_prec _
  | Fp8_prec _, Fp8_prec _
  | Void_prec, Void_prec ->
      ("", "")
  (* BFloat16 conversions *)
  | Bfloat16_prec _, Single_prec _ -> ("bfloat16_to_single(", ")")
  (* The [float] casts below state the precision the operand holds: an operator rendered at [single]
     can be C-typed [int] (a comparison) or [double] (a [0.0] or [1.0 /] literal), which the
     builtin's [float] parameter would otherwise narrow implicitly -- the conversion class the
     parameter guards refuse (gh-ocannl-1768). Value-neutral: the call converted the same way. *)
  | Single_prec _, Bfloat16_prec _ -> ("single_to_bfloat16((float)(", "))")
  | Bfloat16_prec _, Double_prec _ -> ("(double)bfloat16_to_single(", ")")
  (* One step, not via f32 (gh-ocannl-2075): see [double_to_bfloat16]. *)
  | Double_prec _, Bfloat16_prec _ -> ("double_to_bfloat16(", ")")
  (* FP8 conversions *)
  | Fp8_prec _, Single_prec _ -> ("fp8_to_single(", ")")
  | Single_prec _, Fp8_prec _ -> ("single_to_fp8((float)(", "))")
  | Fp8_prec _, Double_prec _ -> ("(double)fp8_to_single(", ")")
  (* One step, not via f32: see [double_to_fp8]. *)
  | Double_prec _, Fp8_prec _ -> ("double_to_fp8(", ")")
  (* Conversions involving BFloat16 and other types *)
  | Bfloat16_prec _, Half_prec _ -> ("FLOAT_TO_HALF(bfloat16_to_single(", "))")
  | Half_prec _, Bfloat16_prec _ -> ("single_to_bfloat16(HALF_TO_FLOAT(", "))")
  | ( Bfloat16_prec _,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("(" ^ c_typ_of_prec to_ ^ ")bfloat16_to_single(", ")")
  (* Every 32-bit integer is exact in double; wider sources need the integer bit codec. *)
  | (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _), Bfloat16_prec _ ->
      ("double_to_bfloat16((double)(", "))")
  | Int64_prec _, Bfloat16_prec _ -> ("ocannl_int64_to_bfloat16_bits(", ")")
  | Uint64_prec _, Bfloat16_prec _ -> ("ocannl_uint64_to_bfloat16_bits(", ")")
  (* Conversions involving FP8 and other types *)
  | Fp8_prec _, Half_prec _ -> ("FLOAT_TO_HALF(fp8_to_single(", "))")
  | Half_prec _, Fp8_prec _ -> ("single_to_fp8(HALF_TO_FLOAT(", "))")
  | ( Fp8_prec _,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("(" ^ c_typ_of_prec to_ ^ ")fp8_to_single(", ")")
  | ( (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _),
      Fp8_prec _ ) ->
      ("single_to_fp8((float)", ")")
  (* BFloat16 <-> FP8 conversions *)
  | Bfloat16_prec _, Fp8_prec _ -> ("single_to_fp8(bfloat16_to_single(", "))")
  | Fp8_prec _, Bfloat16_prec _ -> ("single_to_bfloat16(fp8_to_single(", "))")
  (* Half precision conversions - use macros for zero overhead on native systems *)
  | Half_prec _, Single_prec _ -> ("HALF_TO_FLOAT(", ")")
  | Single_prec _, Half_prec _ -> ("FLOAT_TO_HALF(", ")")
  | Half_prec _, Double_prec _ -> ("(double)HALF_TO_FLOAT(", ")")
  (* One step, not via f32 (gh-ocannl-2075): see [round_to_half]. *)
  | Double_prec _, Half_prec _ -> ("double_to_half(", ")")
  | ( Half_prec _,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("(" ^ c_typ_of_prec to_ ^ ")HALF_TO_FLOAT(", ")")
  | ( (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _),
      Half_prec _ ) ->
      ("FLOAT_TO_HALF((float)", ")")
  (* Uint4x32 conversions - special handling. A scalar widens into a block through the
     [<prec>_to_uint4x32] builtins, but no plain conversion back is defined: the spelling this arm
     used to emit, [uint4x32_to_<prec>], names no builtin, so it rendered a kernel the compiler
     rejected (gh-ocannl-1731). A block reaches a scalar through the uniform operators
     ({!no_plain_uint4x32_conversion}, gh-ocannl-1785). *)
  | Uint4x32_prec _, _ -> no_plain_uint4x32_conversion ~to_
  (* The C table's [<prec>_to_uint4x32] takes the 16- and 8-bit floating formats as their storage
     bits, which [bfloat16] and [fp8] nodes already are; a [half] node is [HALF_T], [_Float16] where
     the compiler has it, so passing it bare converted its VALUE (1.5 became counter 1), unlike the
     host stub and every other backend (gh-ocannl-1704). *)
  | Half_prec _, Uint4x32_prec _ -> ("half_to_uint4x32(HALF_TO_UINT16(", "))")
  | _, Uint4x32_prec _ -> (prec_string from ^ "_to_uint4x32(", ")")
  (* Default case for all other conversions *)
  | _ -> ("(" ^ c_typ_of_prec to_ ^ ")(", ")")

(** {2 *** Pointer representation ***} *)

type voidptr = unit Ctypes.ptr

let sexp_of_voidptr (p : voidptr) = Sexp.Atom Ctypes.(string_of (ptr void) p)

let c_rawptr_to_string (ptr : nativeint) prec =
  "(" ^ c_typ_of_prec prec ^ "*)" ^ Nativeint.Hex.to_string ptr

let rawptr_to_string_hum (ptr : nativeint) prec =
  "(" ^ hum_typ_of_prec prec ^ "*)" ^ Nativeint.Hex.to_string ptr

let c_ptr_to_string (type elem) (ptr : elem Ctypes.ptr) prec =
  c_rawptr_to_string (Ctypes.raw_address_of_ptr @@ Ctypes.to_voidp ptr) prec

let ptr_to_string_hum (type elem) (ptr : elem Ctypes.ptr) prec =
  rawptr_to_string_hum (Ctypes.raw_address_of_ptr @@ Ctypes.to_voidp ptr) prec

(** {2 *** External FFI declarations ***} *)

type axis_padding = { left : int; right : int } [@@deriving sexp, equal]

(* The host-side conversions are unboxed in native code, so a per-cell host write or read allocates
   nothing (narrowings gh-ocannl-1258, widenings gh-ocannl-1333). The bytecode stubs box as
   usual. *)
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

(** The value [c] holds at a narrow float precision, as the exact double it is: the host's own
    narrowing, the one a materialized node's writers apply, rounding to nearest-even with
    infinities, NaN and the sign of zero kept and an overflow narrowing to infinity. The identity at
    every other precision: a wide float literal is rounded by the dialect's own parse, and an
    integer one is the integer refusal's (gh-ocannl-2085). Read by the simplifier's closing walk,
    which gives a constant its slot's value (gh-ocannl-2046). Each format narrows in one step from
    f64, as the host writers and the C backends' [Double_prec] sources do (gh-ocannl-648,
    gh-ocannl-2075). *)
let round_to_prec prec c =
  match prec with
  | Half_prec _ -> round_to_half c
  | Bfloat16_prec _ -> bfloat16_to_single (double_to_bfloat16 c)
  | Fp8_prec _ -> fp8_to_single (double_to_fp8 c)
  | Void_prec | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
  | Uint64_prec _ | Uint4x32_prec _ | Single_prec _ | Double_prec _ ->
      c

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

(** Returns true if the unary operation is homogeneous in precision, meaning its argument should be
    converted to the result precision. *)
let is_homogeneous_prec_unop = function
  | Uint4x32_to_prec_uniform1 -> false (* Heterogeneous: argument must be uint4x32 *)
  | Round_prec -> false (* Heterogeneous: the annotation is the precision rounded to *)
  | _ -> true (* All other unary operations are homogeneous *)

(** Returns true if the vec_unop operation is homogeneous in precision, meaning its argument should
    be converted to the result precision. *)
let is_homogeneous_prec_vec_unop = function
  | Uint4x32_to_prec_uniform -> false (* Heterogeneous: argument must be uint4x32 *)

(** Returns true if the binary operation is homogeneous in precision, meaning its arguments should
    be converted to the result precision. *)
let is_homogeneous_prec_binop = function
  | Uint4x32_to_prec_uniform_lane ->
      false (* Heterogeneous: uint4x32 block and integer lane index *)
  | _ -> true (* All other binary operations are homogeneous *)

(** Returns true if the ternary operation is homogeneous in precision, meaning its arguments should
    be converted to the result precision. *)
let is_homogeneous_prec_ternop = function
  | Where -> false (* Heterogeneous: condition can have different precision *)
  | FMA -> true
  | Mul3 -> true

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
    - [Projection]: the selected operand itself ({!binop_conditionality}).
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

let unop_integer_valuation = function
  | Exp | Log | Exp2 | Log2 | Sin | Cos | Sqrt | Recip | Recip_sqrt | Tanh_approx -> Real_valued
  | Identity | Neg | Relu | Satur01 | Trunc | Round_prec -> Follows_operands
  | Not -> Truth
  | Uint4x32_to_prec_uniform1 -> Integer_table

let binop_integer_valuation = function
  | Add | Sub | Mul | Div | Max | Min | Relu_gate | Satur01_gate -> Follows_operands
  | Cmplt | Cmple | Cmpeq | Cmpne | And | Or -> Truth
  | Mod -> Integer_only
  | Arg1 | Arg2 -> Projection
  | ToPowOf | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane ->
      Integer_table

(** [Where] follows its two arms; its condition keeps its own precision and type, as in C. *)
let ternop_integer_valuation = function Where | Mul3 -> Follows_operands | FMA -> Integer_table

let () =
  (* Ensure that the functions are linked in *)
  let _ = bfloat16_to_single 0 in
  let _ = single_to_bfloat16 0.0 in
  let _ = fp8_to_single 0 in
  let _ = single_to_fp8 0.0 in
  let _ =
    copy_with_padding_c
      (Bigarray.Genarray.create Bigarray.Float32 Bigarray.c_layout [| 1; 1 |])
      (Bigarray.Genarray.create Bigarray.Float32 Bigarray.c_layout [| 1; 1 |])
      [| { left = 0; right = 0 }; { left = 0; right = 0 } |]
  in
  (* A uint4x32 block is four lanes, and the stubs read all four: a shorter array is an
     out-of-bounds read, which the C side now rejects. *)
  let zero4 () = [| 0; 0; 0; 0 |] in
  let _ = threefry4x32 (zero4 ()) (zero4 ()) in
  let _ = threefry4x32_crypto (zero4 ()) (zero4 ()) in
  let _ = threefry4x32_light (zero4 ()) (zero4 ()) in
  let _ = uint4x32_to_single_uniform (zero4 ()) in
  let _ = uint4x32_to_double_uniform (zero4 ()) in
  let _ = uint4x32_to_int32_uniform (zero4 ()) in
  let _ = uint4x32_to_int64_uniform (zero4 ()) in
  let _ = uint4x32_to_uint32_uniform (zero4 ()) in
  let _ = uint4x32_to_uint64_uniform (zero4 ()) in
  let _ = uint4x32_to_byte_uniform (zero4 ()) in
  let _ = uint4x32_to_uint16_uniform (zero4 ()) in
  let _ = uint4x32_to_bfloat16_uniform (zero4 ()) in
  let _ = uint4x32_to_half_uniform (zero4 ()) in
  let _ = uint4x32_to_fp8_uniform (zero4 ()) in
  let _ = single_to_uint4x32 0.0 in
  let _ = double_to_uint4x32 0.0 in
  let _ = int32_to_uint4x32 0 in
  let _ = int64_to_uint4x32 0L in
  let _ = uint32_to_uint4x32 0 in
  let _ = uint64_to_uint4x32 0L in
  let _ = byte_to_uint4x32 0 in
  let _ = uint16_to_uint4x32 0 in
  let _ = bfloat16_to_uint4x32 0 in
  let _ = half_to_uint4x32 0 in
  let _ = fp8_to_uint4x32 0 in
  ()
