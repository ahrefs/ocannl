open Base
module Lazy = Utils.Lazy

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
  | Int64 : (int64, int64_elt) precision
  | Uint64 : (int64, int64_elt) precision
  | Uint4x32 : (Stdlib.Complex.t, Bigarray.complex64_elt) precision
  | Half : (float, float16_elt) precision
  | Bfloat16 : (int, uint16_elt) precision
  | Fp8 : (char, uint8_elt) precision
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

(* Keep the exhaustive sentinel beside this list: a new constructor requires an explicit enumeration
   decision here. *)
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

type prec_family = No_value | Scalar_integer | Packed_integer | Scalar_float

let prec_family = function
  | Void_prec -> No_value
  | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _ ->
      Scalar_integer
  | Uint4x32_prec _ -> Packed_integer
  | Half_prec _ | Bfloat16_prec _ | Fp8_prec _ | Single_prec _ | Double_prec _ -> Scalar_float

let is_integer prec = match prec_family prec with Scalar_integer -> true | _ -> false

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
let scalar_precs = List.filter all_precs ~f:(fun prec -> is_integer prec || is_float prec)
let integer_precs = List.filter scalar_precs ~f:is_integer
let float_precs = List.filter scalar_precs ~f:is_float

let storage_precs =
  List.filter all_precs ~f:(fun prec -> match prec_family prec with No_value -> false | _ -> true)

let index_prec () = if Utils.settings.large_models then int64 else int32

let is_up_to_fp16 = function
  | Half_prec _ | Byte_prec _ | Fp8_prec _ -> true
  | _ (* includes Bfloat16_prec *) -> false

let is_narrow_float = function Half_prec _ | Bfloat16_prec _ | Fp8_prec _ -> true | _ -> false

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

(* The constructor order of [prec]: [equal_prec] and [compare_prec] compare it. *)
let prec_rank = function
  | Void_prec -> 0
  | Byte_prec _ -> 1
  | Uint16_prec _ -> 2
  | Int32_prec _ -> 3
  | Uint32_prec _ -> 4
  | Int64_prec _ -> 5
  | Uint64_prec _ -> 6
  | Uint4x32_prec _ -> 7
  | Half_prec _ -> 8
  | Bfloat16_prec _ -> 9
  | Fp8_prec _ -> 10
  | Single_prec _ -> 11
  | Double_prec _ -> 12

let equal_prec p1 p2 = prec_rank p1 = prec_rank p2
let exact_int_cutoff = 9007199254740992.0

let float_exact_int_limit = function
  | Fp8_prec _ -> Some 8.
  | Bfloat16_prec _ -> Some 256.
  | Half_prec _ -> Some 2048.
  | Single_prec _ -> Some 16777216.
  | Double_prec _ -> Some exact_int_cutoff
  | Void_prec | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
  | Uint64_prec _ | Uint4x32_prec _ ->
      None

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

let integer_constant_converts prec c =
  Float.is_finite c && integer_value_fits prec (Float.round_towards_zero c)

let promoted_to_int = function Byte_prec _ | Uint16_prec _ -> true | _ -> false
let operator_prec prec = if promoted_to_int prec then int32 else prec
let integer_leaf_holds prec c = Float.(abs c < exact_int_cutoff) && integer_value_fits prec c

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

let compare_prec p1 p2 = compare_int (prec_rank p1) (prec_rank p2)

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
  (* No bitwise shifts yet: waiting for a use-case to see how to sensibly introduce them. *)
  | Or
  | And
  | Threefry4x32_crypto
  | Threefry4x32_light
  | Uint4x32_to_prec_uniform_lane
[@@deriving sexp_of, compare, equal, enumerate]

type unop =
  | Identity
  | Relu
  | Satur01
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
  | Trunc
  | Tanh_approx
  | Not
  | Uint4x32_to_prec_uniform1
[@@deriving sexp_of, compare, equal, enumerate]

type vec_unop = Uint4x32_to_prec_uniform [@@deriving sexp_of, compare, equal, enumerate]
type ternop = Where | FMA | Mul3 [@@deriving sexp_of, compare, equal, enumerate]
type op = Ternop of ternop | Binop of binop | Unop of unop [@@deriving sexp_of]

type binop_conditionality = Both_operands | Gated_second | Only_first | Only_second
[@@deriving sexp_of]

type ternop_conditionality = All_three | Cond_and_one_arm [@@deriving sexp_of]

let binop_conditionality = function
  | Arg1 -> Only_first
  | Arg2 -> Only_second
  | Relu_gate | Satur01_gate | Or | And -> Gated_second
  | Add | Sub | Mul | Div | ToPowOf | Max | Min | Mod | Cmplt | Cmple | Cmpeq | Cmpne
  | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane ->
      Both_operands

let ternop_conditionality = function Where -> Cond_and_one_arm | FMA | Mul3 -> All_three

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
  | Uint4x32_to_prec_uniform_lane ->
      0.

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
  | Satur01_gate, prec when is_integer prec -> First 0.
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
    | Uint4x32_to_prec_uniform1 ->
        invalid_arg
          "Ops.interpret_unop: Uint4x32_to_prec_uniform1 argument outside the domain of float"

let interpret_ternop op v1 v2 v3 =
  let open Float in
  match op with
  | Where -> if v1 <> 0. then v2 else v3
  | FMA -> (v1 * v2) + v3
  | Mul3 -> v1 * v2 * v3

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
  | Identity | Neg | Relu | Satur01 | Trunc -> Follows_operands
  | Not -> Truth
  | Uint4x32_to_prec_uniform1 -> Integer_table

let binop_integer_valuation = function
  | Add | Sub | Mul | Div | Max | Min | Relu_gate | Satur01_gate -> Follows_operands
  | Cmplt | Cmple | Cmpeq | Cmpne | And | Or -> Truth
  | Mod -> Integer_only
  | Arg1 | Arg2 -> Projection
  | ToPowOf | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane ->
      Integer_table

let ternop_integer_valuation = function Where | Mul3 -> Follows_operands | FMA -> Integer_table

let neutral_is_identity prec accum ~operand =
  let valuation =
    match operand with
    | Unop op -> unop_integer_valuation op
    | Binop op -> binop_integer_valuation op
    | Ternop op -> ternop_integer_valuation op
  in
  match accum with
  | Add | Mul | Relu_gate | Arg2 -> true
  | (Max | Min) when is_integer prec -> (
      match (operand, valuation) with
      | Unop Identity, _ | _, (Truth | Projection) -> true
      | _, Real_valued -> false
      | _, (Follows_operands | Integer_only | Integer_table) -> not (promoted_to_int prec))
  | Max | Min -> true
  | Satur01_gate -> not (is_integer prec)
  | Or | And -> equal_integer_valuation Truth valuation
  | Sub | Div | ToPowOf | Arg1 | Mod | Cmplt | Cmple | Cmpeq | Cmpne | Threefry4x32_crypto
  | Threefry4x32_light | Uint4x32_to_prec_uniform_lane ->
      false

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

(* cc bridges narrow arithmetic through [single] before narrowing the result. Keep the literal in
   that arithmetic type too, including in the value-select blend. *)
let c_float_literal prec literal = match prec with Single_prec _ -> literal ^ "f" | _ -> literal

(* Both comparisons read the same value, and a nested condition appears in the emitted text once. *)
let c_sat01_gate_condition =
  ( "__extension__ ({ __auto_type ocannl_sat01_x__ = (",
    "); (ocannl_sat01_x__ > 0) & (ocannl_sat01_x__ < 1); })" )

(* The C math library's function for [name] at [prec]: the [double] one for [double], integer and
   fp8 operands, the [float] one (suffix [f]) otherwise. *)
let libm_name prec name =
  match prec with
  | Double_prec _ | Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _
  | Uint64_prec _ | Fp8_prec _ ->
      name
  | Void_prec | Uint4x32_prec _ | Half_prec _ | Bfloat16_prec _ | Single_prec _ -> name ^ "f"

let binop_c_syntax prec v =
  match (v, prec) with
  | Arg1, _ -> invalid_arg "Ops.binop_c_syntax: Arg1 is not an operator"
  | Arg2, _ -> invalid_arg "Ops.binop_c_syntax: Arg2 is not an operator"
  | _, Void_prec -> invalid_arg "Ops.binop_c_syntax: Void precision"
  | Add, _ -> ("(", " +", ")")
  | Sub, _ -> ("(", " -", ")")
  | Mul, _ -> ("(", " *", ")")
  | Div, _ -> ("(", " /", ")")
  | ( ToPowOf,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.binop_c_syntax: ToPowOf not supported for integer precisions"
  | ToPowOf, _ -> (libm_name prec "pow" ^ "(", ",", ")")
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
  | Max, _ -> (libm_name prec "fmax" ^ "(", ",", ")")
  | Min, _ -> (libm_name prec "fmin" ^ "(", ",", ")")
  (* C's [%] takes integer operands only; a float remainder is [fmod], which truncates the quotient
     as [%] does on integers (gh-ocannl-1684). *)
  | Mod, Double_prec _ -> ("fmod(", ",", ")")
  | Mod, (Single_prec _ | Half_prec _ | Bfloat16_prec _ | Fp8_prec _) -> ("fmodf(", ",", ")")
  | Mod, _ -> ("(", " %", ")")
  | Cmplt, _ -> ("(", " <", ")")
  | Cmple, _ -> ("(", " <=", ")")
  | Cmpeq, _ -> ("(", " ==", ")")
  | Cmpne, _ -> ("(", " !=", ")")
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
  | Arg1 | Mod | Threefry4x32_crypto | Threefry4x32_light | Uint4x32_to_prec_uniform_lane | Cmplt
  | Cmple | Cmpeq | Cmpne ->
      invalid_arg "Ops.assign_op_cd_syntax: not an assignment op"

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
  | Uint4x32_to_prec_uniform1 -> "uint4x32_to_prec_uniform1"

let vec_unop_cd_syntax = function Uint4x32_to_prec_uniform -> "uint4x32_to_prec_uniform"

let unop_c_syntax prec op =
  match (op, prec) with
  | Identity, _ -> ("", "")
  (* The integer arms are integer-typed (gh-ocannl-1883), through the common-type comparisons of the
     binary [Max]/[Min] arms; their operand is never float-valued (C_syntax's [integer_op]). *)
  | Relu, (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _)
    ->
      ("OCANNL_MAX(0, ", ")")
  | Relu, Fp8_prec _ -> ("fmax(0, ", ")")
  | Relu, _ ->
      (* See: https://en.cppreference.com/w/c/numeric/math/fmax option (4) *)
      (libm_name prec "fmax" ^ "(0.0, ", ")")
  | ( Satur01,
      (Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _) )
    ->
      ("OCANNL_MAX(0, OCANNL_MIN(1, ", "))")
  | Satur01, Fp8_prec _ -> ("fmax(0, fmin(1, ", "))")
  | Satur01, _ -> (libm_name prec "fmax" ^ "(0.0, " ^ libm_name prec "fmin" ^ "(1.0, ", "))")
  | Exp, _ -> (libm_name prec "exp" ^ "(", ")")
  | Log, _ -> (libm_name prec "log" ^ "(", ")")
  | Exp2, _ -> (libm_name prec "exp2" ^ "(", ")")
  | Log2, _ -> (libm_name prec "log2" ^ "(", ")")
  | Sin, _ -> (libm_name prec "sin" ^ "(", ")")
  | Cos, _ -> (libm_name prec "cos" ^ "(", ")")
  | Sqrt, _ -> (libm_name prec "sqrt" ^ "(", ")")
  | ( Recip,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.unop_c_syntax: Recip not supported for integer precisions"
  | Recip, _ -> ("(" ^ c_float_literal prec "1.0" ^ " / (", "))")
  | ( Recip_sqrt,
      ( Byte_prec _ | Uint16_prec _ | Int32_prec _ | Uint32_prec _ | Int64_prec _ | Uint64_prec _
      | Fp8_prec _ ) ) ->
      invalid_arg "Ops.unop_c_syntax: Recip_sqrt not supported for integer precisions"
  | Recip_sqrt, _ -> ("(" ^ c_float_literal prec "1.0" ^ " / " ^ libm_name prec "sqrt" ^ "(", "))")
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
  | Tanh_approx, _ -> (libm_name prec "tanh" ^ "(", ")")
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

type voidptr = unit Ctypes.ptr

let sexp_of_voidptr (p : voidptr) = Sexp.Atom Ctypes.(string_of (ptr void) p)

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

external double_to_bfloat16 : (float[@unboxed]) -> (int[@untagged])
  = "arrayjit_double_to_bfloat16" "arrayjit_double_to_bfloat16_unboxed"
[@@noalloc]

external round_to_half : (float[@unboxed]) -> (float[@unboxed])
  = "arrayjit_round_to_half" "arrayjit_round_to_half_unboxed"
[@@noalloc]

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

external threefry4x32_light : int array -> int array -> int array
  = "arrayjit_threefry4x32_light_ocaml"

external threefry4x32 : int array -> int array -> int array = "arrayjit_threefry4x32_ocaml"

external uint4x32_to_single_uniform : int array -> float
  = "arrayjit_uint4x32_to_single_uniform_ocaml"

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

let is_homogeneous_prec_unop = function
  | Uint4x32_to_prec_uniform1 -> false (* Heterogeneous: argument must be uint4x32 *)
  | _ -> true (* All other unary operations are homogeneous *)

let is_homogeneous_prec_vec_unop = function
  | Uint4x32_to_prec_uniform -> false (* Heterogeneous: argument must be uint4x32 *)

let is_homogeneous_prec_binop = function
  | Uint4x32_to_prec_uniform_lane ->
      false (* Heterogeneous: uint4x32 block and integer lane index *)
  | _ -> true (* All other binary operations are homogeneous *)

let is_homogeneous_prec_ternop = function
  | Where -> false (* Heterogeneous: condition can have different precision *)
  | FMA -> true
  | Mul3 -> true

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
