(* HIP supports CUDA's device intrinsics (__uint2float_rn, __hiloint2double, __funnelshift_l,
   make_uint4, ...) via its CUDA-compatibility headers, so the shared definitions differ between the
   vendors only in the names of the narrow float types. *)

type entry = string * string * string list

let bfloat16 ~prefix = prefix ^ "bfloat16"
let fp8 ~prefix = prefix ^ "fp8_e5m2"
let fp8_storage ~prefix = prefix ^ "fp8_storage_t"

(* The CUDA and HIP integer extrema compare in the operands' usual arithmetic common type. Check
   both deduced types before conversion, using a trait for the scalar types OCANNL emits so the
   runtime compiler needs no host C++ library headers. *)
let extrema_builtins =
  let extrema name comparison =
    ( name,
      Printf.sprintf
        {|template <typename A, typename B>
__device__ __forceinline__ decltype(A() + B()) %s(A a, B b) {
  static_assert(ocannl_is_integral<A>::value && ocannl_is_integral<B>::value,
                "%s requires integral operands");
  typedef decltype(A() + B()) C;
  C x = (C)a, y = (C)b;
  return x %s y ? x : y;
}|}
        name name comparison,
      [ "ocannl_is_integral" ] )
  in
  [
    ( "ocannl_is_integral",
      {|template <typename T> struct ocannl_is_integral { static constexpr bool value = false; };
#define ocannl_declare_integral_type(T) \
  template <> struct ocannl_is_integral<T> { static constexpr bool value = true; };
ocannl_declare_integral_type(bool)
ocannl_declare_integral_type(char)
ocannl_declare_integral_type(signed char)
ocannl_declare_integral_type(unsigned char)
ocannl_declare_integral_type(short)
ocannl_declare_integral_type(unsigned short)
ocannl_declare_integral_type(int)
ocannl_declare_integral_type(unsigned int)
ocannl_declare_integral_type(long)
ocannl_declare_integral_type(unsigned long)
ocannl_declare_integral_type(long long)
ocannl_declare_integral_type(unsigned long long)
#undef ocannl_declare_integral_type|},
      [] );
    extrema "ocannl_max" ">";
    extrema "ocannl_min" "<";
  ]

(* Keep the bounds typed at the call site. Give half its own builtin key because CUDA chooses its
   architecture floor from the intrinsics in the selected prelude. *)
let sat01_builtins =
  [
    ( "ocannl_sat01_open",
      {|template <typename T, typename Bound>
__device__ __forceinline__ bool ocannl_sat01_open(T x, Bound lo, Bound hi) {
  return x > lo && x < hi;
}|},
      [] );
    ( "ocannl_sat01_open_half",
      {|__device__ __forceinline__ bool ocannl_sat01_open_half(__half x) {
  return __hgt(x, __ushort_as_half((unsigned short)0x0000U))
      && __hlt(x, __ushort_as_half((unsigned short)0x3C00U));
}|},
      [] );
  ]

(* Floating [pow] for the CUDA-like dialects, whose fast math (CUDA's [--use_fast_math], HIP's
   [-ffast-math]) may lower [powf] to [exp2(y * log2(x))]: NaN for every negative base, integral
   exponents included (gh-ocannl-1240). An integral exponent takes the vendor [pow] of the base's
   magnitude and restores the sign from the exponent's parity, which is what C [pow] does; any other
   exponent -- fractional, or NaN -- keeps the vendor domain, so a negative base under a fractional
   exponent stays NaN. A zero exponent gives 1 for every base -- signed zeros, infinities and NaN
   included -- as in C and as the integer-power helper defines it: the fast-math lowering reads [0 *
   log2(0)] and [0 * log2(inf)] as NaN. Likewise C's other powers the lowering reads as NaN
   (gh-ocannl-1684, measured on CUDA): [pow(+1, y)] is 1 for every [y], NaN included, and [pow(-1,
   +-inf)] is 1, where [inf * log2(1)] is NaN; and a non-integral exponent of [-0] or [-inf] takes
   the base's magnitude, as C does ([pow(-inf, 0.5) = +inf]), where [log2] of a negative base is
   NaN. A domain fix, not a correctly rounded [pow]: the magnitude is the vendor's.

   Both operands are classified by their bits, which fast math can neither fold nor flush: the
   base's sign bit, so [-0] counts as negative ([(-0)^3 = -0]); and the exponent's magnitude bits,
   so that only [+-0] takes the identity, every nonzero exponent below 1 -- subnormals included,
   which CUDA's [--ftz=true] (implied by [--use_fast_math]) would otherwise compare equal to 0 --
   stays fractional, and NaN stays NaN. Only a normal exponent of magnitude at least 1 reaches
   [trunc], where flushing cannot reach. Every integer beyond the mantissa's reach is even, which
   the integer-conversion guard encodes. Known integral exponents never get here
   ([C_syntax.integer_power_doc] takes them).

   Together with the integer-power helpers, these are the power helpers of the CUDA-like dialects
   exactly as [Builtins_cuda] and [Builtins_hip] emit them: the one definition both backends
   prepend, and the source the host emulation test
   ([test/operations/runtime_power_fast_math_emulation]) compiles, so it checks what ships. *)
let power_builtins =
  let prefix = "__device__ __forceinline__" in
  let make ~typ ~name ~bits_typ ~to_bits ~magnitude_mask ~one ~infinity ~pow ~trunc ~fabs ~int_typ
      ~int_limit =
    let x_negative =
      Printf.sprintf "(%s(x) >> %d) != 0" to_bits (if typ = "float" then 31 else 63)
    in
    ( name,
      Printf.sprintf
        {|%s %s %s(%s x, %s y) {
  %s y_magnitude = %s(y) & %s, x_magnitude = %s(x) & %s;
  if (y_magnitude == 0) return 1;
  if (x_magnitude == %s && (!(%s) || y_magnitude == %s)) return 1;
  if ((%s) && (x_magnitude == 0 || x_magnitude == %s)
      && (y_magnitude < %s || (y_magnitude < %s && %s(y) != y))) return %s(%s(x), y);
  if (!(%s) || y_magnitude < %s || y_magnitude > %s || %s(y) != y) return %s(x, y);
  %s magnitude = %s(%s(x), y);
  return (%s(y) < %s && ((%s)y & 1) != 0) ? -magnitude : magnitude;
}|}
        prefix typ name typ typ bits_typ to_bits magnitude_mask to_bits magnitude_mask one
        x_negative infinity x_negative infinity one infinity trunc pow fabs x_negative one infinity
        trunc pow typ pow fabs fabs int_limit int_typ,
      [] )
  in
  Builtins_cc.integer_power_builtins ~prefix ~supports_double:true ~dialect:`Cuda_like
  @ [
      make ~typ:"float" ~name:"ocannl_pow_f32" ~bits_typ:"unsigned int" ~to_bits:"__float_as_uint"
        ~magnitude_mask:"0x7fffffffu" ~one:"0x3f800000u" ~infinity:"0x7f800000u" ~pow:"powf"
        ~trunc:"truncf" ~fabs:"fabsf" ~int_typ:"int" ~int_limit:"16777216.0f";
      make ~typ:"double" ~name:"ocannl_pow_f64" ~bits_typ:"unsigned long long"
        ~to_bits:"(unsigned long long)__double_as_longlong" ~magnitude_mask:"0x7fffffffffffffffull"
        ~one:"0x3ff0000000000000ull" ~infinity:"0x7ff0000000000000ull" ~pow:"pow" ~trunc:"trunc"
        ~fabs:"fabs" ~int_typ:"long long" ~int_limit:"9007199254740992.0";
    ]

let operator_builtins = power_builtins @ sat01_builtins @ extrema_builtins

let float_vector_types =
  [
    ("uint4x32_t", {|typedef struct {
    unsigned int v[4];
} uint4x32_t;|}, []);
    (* The 16-byte alignment lets the [Vectorized] packed rendering (gh-ocannl-463) load/store these
       through [reinterpret_cast] as single 128-bit transactions (llm.c's Packed128); it is harmless
       for the value-typed [Set_from_vec] uses. *)
    ("float4_t", {|typedef struct __align__(16) { float v[4]; } float4_t;|}, []);
    ("double2_t", {|typedef struct __align__(16) { double v[2]; } double2_t;|}, []);
  ]

let integer_vector_types =
  [
    (* The coordinate table of the converted [d] boundary of CUDA's wmma (gh-ocannl-925,
       [Cuda_backend.wmma_d_boundary_lines]) and HIP's rocWMMA (gh-ocannl-1064, [Hip_backend]'s
       [mma_d_boundary_lines]): entry [16 * row + col] holds that number, so a 16x16 float
       accumulator fragment [load_matrix_sync]ed from it names, per lane and element, the matrix
       coordinate the fragment type keeps there. 32-byte alignment is CUDA's [load_matrix_sync]'s
       pointer requirement. *)
    ( "ocannl_wmma_rc16",
      "__device__ __align__(32) float ocannl_wmma_rc16[256] = {"
      ^ String.concat ", " (List.init 256 (Printf.sprintf "%d.f"))
      ^ "};",
      [] );
    ("int32x4_t", {|typedef struct { int v[4]; } int32x4_t;|}, []);
    ("int64x2_t", {|typedef struct { long long v[2]; } int64x2_t;|}, []);
    ("int8x16_t", {|typedef struct { signed char v[16]; } int8x16_t;|}, []);
    ("uint16x8_t", {|typedef struct { unsigned short v[8]; } uint16x8_t;|}, []);
  ]

(* Like [fp8x16_t] and [half8_t], the elements are the class type: [Set_from_vec] assigns them to
   the bfloat16 array cells without a cast, and the vendor's bfloat16 has no assignment from an
   integer type -- an [unsigned short] element would be converted by *value* (a bit pattern of
   0x3F80 becoming 16256.0) instead of reinterpreted. *)
let bfloat16x8_t ~prefix =
  ( "bfloat16x8_t",
    Printf.sprintf {|typedef struct __align__(16) { %s v[8]; } bfloat16x8_t;|} (bfloat16 ~prefix),
    [] )

let unsigned_and_narrow_vector_types ~prefix =
  [
    ("uint8x16_t", {|typedef struct { unsigned char v[16]; } uint8x16_t;|}, []);
    ("uint32x4_t", {|typedef struct { unsigned int v[4]; } uint32x4_t;|}, []);
    ("uint64x2_t", {|typedef struct { unsigned long long v[2]; } uint64x2_t;|}, []);
    (* Elements are the vendor's fp8 class type (not a plain integer): the [Set_from_vec] emission
       assigns vector elements to the fp8 array cells without a cast, and that class has no
       assignment from integer types. The 16-byte alignment supports the [Vectorized] packed
       [reinterpret_cast] loads/stores, like float4_t above. *)
    ( "fp8x16_t",
      Printf.sprintf {|typedef struct __align__(16) { %s v[16]; } fp8x16_t;|} (fp8 ~prefix),
      [] );
    ("half8_t", {|typedef struct __align__(16) { __half v[8]; } half8_t;|}, []);
  ]

let uniform_draws ~prefix =
  [
    ( "uint32_to_single_uniform",
      {|__device__ __forceinline__ float uint32_to_single_uniform(unsigned int x) {
  /* Use __uint2float_rn for correct rounding */
  return __uint2float_rn(x >> 8) * (1.0f / 16777216.0f);
}|},
      [] );
    (* The narrow draws are below 1 by construction (gh-ocannl-1434): the single draw, its f32
       mantissa bits the narrow type lacks cleared (truncation toward zero), is representable in
       that type, so the conversion is exact under any rounding mode and renders what the C table's
       [uint32_to_half_uniform] / [uint32_to_bfloat16_uniform] draw, bitwise. *)
    ( "uint32_to_half_uniform",
      {|__device__ __forceinline__ __half uint32_to_half_uniform(unsigned int x) {
  return __float2half(__uint_as_float(__float_as_uint(uint32_to_single_uniform(x)) & 0xFFFFE000u));
}|},
      [ "uint32_to_single_uniform" ] );
    ( "uint32_to_bfloat16_uniform",
      Printf.sprintf
        {|__device__ __forceinline__ %s uint32_to_bfloat16_uniform(unsigned int x) {
  return __float2bfloat16(__uint_as_float(__float_as_uint(uint32_to_single_uniform(x)) & 0xFFFF0000u));
}|}
        (bfloat16 ~prefix),
      [ "uint32_to_single_uniform" ] );
    (* The fp8 draw truncates too (gh-ocannl-1486), in integers and bit casts, exactly as the C
       table's [uint32_to_fp8_uniform] (which explains the construction). Assign through the storage
       member: constructing the fp8 class from the byte would be a numeric conversion, not a bit
       reinterpretation. *)
    ( "uint32_to_fp8_uniform",
      Printf.sprintf
        {|__device__ __forceinline__ %s uint32_to_fp8_uniform(unsigned int x) {
  %s result;
  result.__x = (%s)(x < 0x40000u ? x >> 16
                    : (__float_as_uint(uint32_to_single_uniform(x)) >> 21) - 448u);
  return result;
}|}
        (fp8 ~prefix) (fp8 ~prefix) (fp8_storage ~prefix),
      [ "uint32_to_single_uniform" ] );
    ( "uint32_to_double_uniform",
      {|__device__ __forceinline__ double uint32_to_double_uniform(unsigned int x) {
  return __uint2double_rn(x) * (1.0 / 4294967296.0);
}|},
      [] );
    ( "uint4x32_to_single_uniform",
      {|__device__ float uint4x32_to_single_uniform(uint4x32_t x) {
  return uint32_to_single_uniform(x.v[0]);
}|},
      [ "uint4x32_t"; "uint32_to_single_uniform" ] );
    ( "uint4x32_to_double_uniform",
      (* Combine the lanes as an integer and convert NUMERICALLY before scaling (mirroring
         builtins.c); bit-casting the lanes to a double (via [__longlong_as_double]) would yield
         NaN/Inf/huge values instead of [0, 1). Only the top 53 bits are used so the conversion is
         exact and the result stays below 1.0 (all 64 bits could round up to 2^64, yielding exactly
         1.0). *)
      {|__device__ double uint4x32_to_double_uniform(uint4x32_t x) {
  unsigned long long combined = ((unsigned long long)x.v[1] << 32) | x.v[0];
  return (double)(combined >> 11) * (1.0 / 9007199254740992.0);
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_int32_uniform",
      {|__device__ int uint4x32_to_int32_uniform(uint4x32_t x) {
  return (int)x.v[0];
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_i64_uniform",
      {|__device__ long long uint4x32_to_i64_uniform(uint4x32_t x) {
  return __double_as_longlong(__hiloint2double(x.v[1], x.v[0]));
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_u32_uniform",
      {|__device__ unsigned int uint4x32_to_u32_uniform(uint4x32_t x) {
  return x.v[0];
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_u64_uniform",
      {|__device__ unsigned long long uint4x32_to_u64_uniform(uint4x32_t x) {
  return (unsigned long long)__double_as_longlong(__hiloint2double(x.v[1], x.v[0]));
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_uint32_uniform",
      {|__device__ unsigned int uint4x32_to_uint32_uniform(uint4x32_t x) {
  return uint4x32_to_u32_uniform(x);
}|},
      [ "uint4x32_t"; "uint4x32_to_u32_uniform" ] );
    ( "uint4x32_to_uint64_uniform",
      {|__device__ unsigned long long uint4x32_to_uint64_uniform(uint4x32_t x) {
  return uint4x32_to_u64_uniform(x);
}|},
      [ "uint4x32_t"; "uint4x32_to_u64_uniform" ] );
    ( "uint4x32_to_i8_uniform",
      {|__device__ signed char uint4x32_to_i8_uniform(uint4x32_t x) {
  return (signed char)(x.v[0] & 0xFF);
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_u8_uniform",
      {|__device__ unsigned char uint4x32_to_u8_uniform(uint4x32_t x) {
  return (unsigned char)(x.v[0] & 0xFF);
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_byte_uniform",
      {|__device__ unsigned char uint4x32_to_byte_uniform(uint4x32_t x) {
  return uint4x32_to_u8_uniform(x);
}|},
      [ "uint4x32_t"; "uint4x32_to_u8_uniform" ] );
    ( "uint4x32_to_uint16_uniform",
      {|__device__ unsigned short uint4x32_to_uint16_uniform(uint4x32_t x) {
  return (unsigned short)(x.v[0] & 0xFFFF);
}|},
      [ "uint4x32_t" ] );
    ( "uint4x32_to_int64_uniform",
      {|__device__ long long uint4x32_to_int64_uniform(uint4x32_t x) {
  return uint4x32_to_i64_uniform(x);
}|},
      [ "uint4x32_t"; "uint4x32_to_i64_uniform" ] );
    ( "uint4x32_to_bfloat16_uniform",
      Printf.sprintf
        {|__device__ %s uint4x32_to_bfloat16_uniform(uint4x32_t x) {
  return uint32_to_bfloat16_uniform(x.v[0]);
}|}
        (bfloat16 ~prefix),
      [ "uint4x32_t"; "uint32_to_bfloat16_uniform" ] );
    ( "uint4x32_to_fp8_uniform",
      Printf.sprintf
        {|__device__ %s uint4x32_to_fp8_uniform(uint4x32_t x) {
  return uint32_to_fp8_uniform(x.v[0]);
}|}
        (fp8 ~prefix),
      [ "uint4x32_t"; "uint32_to_fp8_uniform" ] );
    ( "uint4x32_to_half_uniform",
      {|__device__ __half uint4x32_to_half_uniform(uint4x32_t x) {
  return uint32_to_half_uniform(x.v[0]);
}|},
      [ "uint4x32_t"; "uint32_to_half_uniform" ] );
    ( "uint4x32_to_single_uniform_vec",
      {|__device__ float4_t uint4x32_to_single_uniform_vec(uint4x32_t x) {
  float4_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i] = uint32_to_single_uniform(x.v[i]);
  }
  return result;
}|},
      [ "uint4x32_t"; "float4_t"; "uint32_to_single_uniform" ] );
    ( "uint4x32_to_double_uniform_vec",
      (* Numeric top-53-bits integer-to-double conversion, like the scalar variant (see the note
         there). *)
      {|__device__ double2_t uint4x32_to_double_uniform_vec(uint4x32_t x) {
  double2_t result;
  result.v[0] = (double)((((unsigned long long)x.v[1] << 32) | x.v[0]) >> 11) * (1.0 / 9007199254740992.0);
  result.v[1] = (double)((((unsigned long long)x.v[3] << 32) | x.v[2]) >> 11) * (1.0 / 9007199254740992.0);
  return result;
}|},
      [ "uint4x32_t"; "double2_t" ] );
    ( "uint4x32_to_int32_uniform_vec",
      {|__device__ int32x4_t uint4x32_to_int32_uniform_vec(uint4x32_t x) {
  int32x4_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i] = (int)x.v[i];
  }
  return result;
}|},
      [ "uint4x32_t"; "int32x4_t" ] );
    ( "uint4x32_to_i64_uniform_vec",
      {|__device__ int64x2_t uint4x32_to_i64_uniform_vec(uint4x32_t x) {
  int64x2_t result;
  result.v[0] = __double_as_longlong(__hiloint2double(x.v[1], x.v[0]));
  result.v[1] = __double_as_longlong(__hiloint2double(x.v[3], x.v[2]));
  return result;
}|},
      [ "uint4x32_t"; "int64x2_t" ] );
    ( "uint4x32_to_i8_uniform_vec",
      {|__device__ int8x16_t uint4x32_to_i8_uniform_vec(uint4x32_t x) {
  int8x16_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i*4 + 0] = (signed char)(x.v[i] & 0xFF);
    result.v[i*4 + 1] = (signed char)((x.v[i] >> 8) & 0xFF);
    result.v[i*4 + 2] = (signed char)((x.v[i] >> 16) & 0xFF);
    result.v[i*4 + 3] = (signed char)((x.v[i] >> 24) & 0xFF);
  }
  return result;
}|},
      [ "uint4x32_t"; "int8x16_t" ] );
    ( "uint4x32_to_u16_uniform_vec",
      {|__device__ uint16x8_t uint4x32_to_u16_uniform_vec(uint4x32_t x) {
  uint16x8_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i*2 + 0] = (unsigned short)(x.v[i] & 0xFFFF);
    result.v[i*2 + 1] = (unsigned short)((x.v[i] >> 16) & 0xFFFF);
  }
  return result;
}|},
      [ "uint4x32_t"; "uint16x8_t" ] );
    ( "uint4x32_to_bfloat16_uniform_vec",
      {|__device__ bfloat16x8_t uint4x32_to_bfloat16_uniform_vec(uint4x32_t x) {
  bfloat16x8_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    // Each word's low then high 16 bits, moved to the top of a word (see the C table)
    result.v[i*2 + 0] = uint32_to_bfloat16_uniform(x.v[i] << 16);
    result.v[i*2 + 1] = uint32_to_bfloat16_uniform(x.v[i] & 0xFFFF0000u);
  }
  return result;
}|},
      [ "uint4x32_t"; "bfloat16x8_t"; "uint32_to_bfloat16_uniform" ] );
    ( "uint4x32_to_half_uniform_vec",
      {|__device__ half8_t uint4x32_to_half_uniform_vec(uint4x32_t x) {
  half8_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    // Each word's low then high 16 bits, moved to the top of a word (see the C table)
    result.v[i*2 + 0] = uint32_to_half_uniform(x.v[i] << 16);
    result.v[i*2 + 1] = uint32_to_half_uniform(x.v[i] & 0xFFFF0000u);
  }
  return result;
}|},
      [ "uint4x32_t"; "half8_t"; "uint32_to_half_uniform" ] );
    (* The [Uint4x32_to_prec_uniform] emission names helpers by [Ops.prec_string]
       ("uint4x32_to_int64_uniform_vec", ...), while the workhorse definitions above use short
       names; provide the emitted names as wrappers (mirroring builtins.c, which defines the long
       names directly). Return types match [vec_typ_of_prec]; fp8's wrapper is defined further below
       with the fp8-typed pack. *)
    ( "uint4x32_to_int64_uniform_vec",
      {|__device__ int64x2_t uint4x32_to_int64_uniform_vec(uint4x32_t x) {
  return uint4x32_to_i64_uniform_vec(x);
}|},
      [ "uint4x32_t"; "int64x2_t"; "uint4x32_to_i64_uniform_vec" ] );
    ( "uint4x32_to_uint16_uniform_vec",
      {|__device__ uint16x8_t uint4x32_to_uint16_uniform_vec(uint4x32_t x) {
  return uint4x32_to_u16_uniform_vec(x);
}|},
      [ "uint4x32_t"; "uint16x8_t"; "uint4x32_to_u16_uniform_vec" ] );
    ( "uint4x32_to_byte_uniform_vec",
      {|__device__ int8x16_t uint4x32_to_byte_uniform_vec(uint4x32_t x) {
  return uint4x32_to_i8_uniform_vec(x);
}|},
      [ "uint4x32_t"; "int8x16_t"; "uint4x32_to_i8_uniform_vec" ] );
  ]

let uint4x32_to_u8_uniform_vec =
  ( "uint4x32_to_u8_uniform_vec",
    {|__device__ uint8x16_t uint4x32_to_u8_uniform_vec(uint4x32_t x) {
  uint8x16_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i*4 + 0] = (unsigned char)(x.v[i] & 0xFF);
    result.v[i*4 + 1] = (unsigned char)((x.v[i] >> 8) & 0xFF);
    result.v[i*4 + 2] = (unsigned char)((x.v[i] >> 16) & 0xFF);
    result.v[i*4 + 3] = (unsigned char)((x.v[i] >> 24) & 0xFF);
  }
  return result;
}|},
    [ "uint4x32_t"; "uint8x16_t" ] )

let uint4x32_to_fp8_uniform_vec =
  ( "uint4x32_to_fp8_uniform_vec",
    {|__device__ fp8x16_t uint4x32_to_fp8_uniform_vec(uint4x32_t x) {
  /* Each word's bytes, lowest first, moved to the top of a word (see the C table) */
  fp8x16_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i*4 + 0] = uint32_to_fp8_uniform(x.v[i] << 24);
    result.v[i*4 + 1] = uint32_to_fp8_uniform((x.v[i] << 16) & 0xFF000000u);
    result.v[i*4 + 2] = uint32_to_fp8_uniform((x.v[i] << 8) & 0xFF000000u);
    result.v[i*4 + 3] = uint32_to_fp8_uniform(x.v[i] & 0xFF000000u);
  }
  return result;
}|},
    [ "uint4x32_t"; "fp8x16_t"; "uint32_to_fp8_uniform" ] )

let wide_uniforms_lanes_and_counters ~prefix =
  [
    ( "uint4x32_to_uint32_uniform_vec",
      {|__device__ uint32x4_t uint4x32_to_uint32_uniform_vec(uint4x32_t x) {
  uint32x4_t result;
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    result.v[i] = x.v[i];
  }
  return result;
}|},
      [ "uint4x32_t"; "uint32x4_t" ] );
    ( "uint4x32_to_uint64_uniform_vec",
      {|__device__ uint64x2_t uint4x32_to_uint64_uniform_vec(uint4x32_t x) {
  uint64x2_t result;
  result.v[0] = ((unsigned long long)x.v[1] << 32) | x.v[0];
  result.v[1] = ((unsigned long long)x.v[3] << 32) | x.v[2];
  return result;
}|},
      [ "uint4x32_t"; "uint64x2_t" ] );
    (* Lane extraction from the packed uniform conversion (gh-509 task 4): minted by the virtualizer
       to inline packed-uniform results per cell. Implemented via the _vec builtins so the value
       stream is bitwise-identical to the vectorized stores by construction. *)
    ( "uint4x32_to_single_uniform_lane",
      {|__device__ float uint4x32_to_single_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_single_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_single_uniform_vec" ] );
    ( "uint4x32_to_double_uniform_lane",
      {|__device__ double uint4x32_to_double_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_double_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_double_uniform_vec" ] );
    ( "uint4x32_to_int32_uniform_lane",
      {|__device__ int uint4x32_to_int32_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_int32_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_int32_uniform_vec" ] );
    ( "uint4x32_to_int64_uniform_lane",
      {|__device__ long long uint4x32_to_int64_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_int64_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_int64_uniform_vec" ] );
    ( "uint4x32_to_byte_uniform_lane",
      {|__device__ unsigned char uint4x32_to_byte_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_byte_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_byte_uniform_vec" ] );
    ( "uint4x32_to_uint16_uniform_lane",
      {|__device__ unsigned short uint4x32_to_uint16_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_uint16_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_uint16_uniform_vec" ] );
    ( "uint4x32_to_bfloat16_uniform_lane",
      Printf.sprintf
        {|__device__ %s uint4x32_to_bfloat16_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_bfloat16_uniform_vec(x).v[lane];
}|}
        (bfloat16 ~prefix),
      [ "uint4x32_t"; "uint4x32_to_bfloat16_uniform_vec" ] );
    ( "uint4x32_to_half_uniform_lane",
      {|__device__ __half uint4x32_to_half_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_half_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_half_uniform_vec" ] );
    ( "uint4x32_to_fp8_uniform_lane",
      Printf.sprintf
        {|__device__ %s uint4x32_to_fp8_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_fp8_uniform_vec(x).v[lane];
}|}
        (fp8 ~prefix),
      [ "uint4x32_t"; "uint4x32_to_fp8_uniform_vec" ] );
    ( "uint4x32_to_uint32_uniform_lane",
      {|__device__ unsigned int uint4x32_to_uint32_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_uint32_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_uint32_uniform_vec" ] );
    ( "uint4x32_to_uint64_uniform_lane",
      {|__device__ unsigned long long uint4x32_to_uint64_uniform_lane(uint4x32_t x, int lane) {
  return uint4x32_to_uint64_uniform_vec(x).v[lane];
}|},
      [ "uint4x32_t"; "uint4x32_to_uint64_uniform_vec" ] );
    ( "single_to_uint4x32",
      {|__device__ uint4x32_t single_to_uint4x32(float x) {
  unsigned int bits = __float_as_uint(x);
  uint4x32_t result = {{bits, 0, 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "double_to_uint4x32",
      {|__device__ uint4x32_t double_to_uint4x32(double x) {
  unsigned long long bits = __double_as_longlong(x);
  uint4x32_t result = {{(unsigned int)(bits & 0xFFFFFFFF), (unsigned int)(bits >> 32), 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "int32_to_uint4x32",
      {|__device__ uint4x32_t int32_to_uint4x32(int x) {
  /* Spread bits across all 4 components for better entropy with light threefry.
     Without this, consecutive counter values produce nearly identical v[0] outputs
     from 2-round threefry, causing periodicity in random number generation. */
  unsigned int u = (unsigned int)x;
  uint4x32_t result = {{
      u,
      u ^ 0x9E3779B9,              /* golden ratio constant */
      u ^ 0x6C078965,              /* Knuth's MMIX constant */
      u ^ ((u << 16) | (u >> 16))  /* bit rotation */
  }};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "int64_to_uint4x32",
      {|__device__ uint4x32_t int64_to_uint4x32(long long x) {
  unsigned long long bits = (unsigned long long)x;
  uint4x32_t result = {{(unsigned int)(bits & 0xFFFFFFFF), (unsigned int)(bits >> 32), 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "uint32_to_uint4x32",
      {|__device__ uint4x32_t uint32_to_uint4x32(unsigned int x) {
  /* Spread bits across all 4 components for better entropy with light threefry.
     Without this, consecutive counter values produce nearly identical v[0] outputs
     from 2-round threefry, causing periodicity in random number generation. */
  uint4x32_t result = {{
      x,
      x ^ 0x9E3779B9,              /* golden ratio constant */
      x ^ 0x6C078965,              /* Knuth's MMIX constant */
      x ^ ((x << 16) | (x >> 16))  /* bit rotation */
  }};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "uint64_to_uint4x32",
      {|__device__ uint4x32_t uint64_to_uint4x32(unsigned long long x) {
  uint4x32_t result = {{(unsigned int)(x & 0xFFFFFFFF), (unsigned int)(x >> 32), 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "byte_to_uint4x32",
      {|__device__ uint4x32_t byte_to_uint4x32(unsigned char x) {
  uint4x32_t result = {{(unsigned int)x, 0, 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "uint16_to_uint4x32",
      {|__device__ uint4x32_t uint16_to_uint4x32(unsigned short x) {
  uint4x32_t result = {{(unsigned int)x, 0, 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "bfloat16_to_uint4x32",
      Printf.sprintf
        {|__device__ uint4x32_t bfloat16_to_uint4x32(%s x) {
  uint4x32_t result = {{(unsigned int)__bfloat16_as_ushort(x), 0, 0, 0}};
  return result;
}|}
        (bfloat16 ~prefix),
      [ "uint4x32_t" ] );
    ( "half_to_uint4x32",
      {|__device__ uint4x32_t half_to_uint4x32(__half x) {
  unsigned short bits = __half_as_ushort(x);
  uint4x32_t result = {{(unsigned int)bits, 0, 0, 0}};
  return result;
}|},
      [ "uint4x32_t" ] );
    ( "fp8_to_uint4x32",
      Printf.sprintf
        {|__device__ uint4x32_t fp8_to_uint4x32(%s x) {
  /* Spread the raw bit pattern, matching the CC backend's byte-typed fp8. */
  uint4x32_t result = {{(unsigned int)x.__x, 0, 0, 0}};
  return result;
}|}
        (fp8 ~prefix),
      [ "uint4x32_t" ] );
    ("THREEFRY_C240", {|__device__ __constant__ unsigned int THREEFRY_C240 = 0x1BD11BDA;|}, []);
    ( "THREEFRY_ROTATION",
      {|__device__ __constant__ unsigned int THREEFRY_ROTATION[8][4] = {
    {13, 15, 26, 6},
    {17, 29, 16, 24},
    {13, 15, 26, 6},
    {17, 29, 16, 24},
    {13, 15, 26, 6},
    {17, 29, 16, 24},
    {13, 15, 26, 6},
    {17, 29, 16, 24}
};|},
      [] );
    ( "rotl32",
      {|__device__ __forceinline__ unsigned int rotl32(unsigned int x, unsigned int n) {
    return __funnelshift_l(x, x, n);
}|},
      [] );
    ( "threefry_round",
      {|__device__ __forceinline__ void threefry_round(uint4 &x, unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3) {
    x.x += x.y; x.y = rotl32(x.y, r0); x.y ^= x.x;
    x.z += x.w; x.w = rotl32(x.w, r1); x.w ^= x.z;
    
    unsigned int tmp = x.y;
    x.y = x.w;
    x.w = tmp;
    
    x.x += x.y; x.y = rotl32(x.y, r2); x.y ^= x.x;
    x.z += x.w; x.w = rotl32(x.w, r3); x.w ^= x.z;
    
    tmp = x.y;
    x.y = x.w;
    x.w = tmp;
}|},
      [ "rotl32" ] );
    ( "arrayjit_threefry4x32_crypto",
      {|__device__ uint4x32_t arrayjit_threefry4x32_crypto(uint4x32_t key, uint4x32_t counter) {
    uint4 x = make_uint4(counter.v[0], counter.v[1], counter.v[2], counter.v[3]);
    uint4 k = make_uint4(key.v[0], key.v[1], key.v[2], key.v[3]);
    
    /* Compute ks[4] */
    unsigned int ks4 = k.x ^ k.y ^ k.z ^ k.w ^ THREEFRY_C240;
    
    /* Initial key injection */
    x.x += k.x;
    x.y += k.y;
    x.z += k.z;
    x.w += k.w;
    
    /* Unrolled 20 rounds with key injections */
    #pragma unroll
    for (int round = 0; round < 20; round += 4) {
        threefry_round(x, THREEFRY_ROTATION[0][0], THREEFRY_ROTATION[0][1], 
                          THREEFRY_ROTATION[0][2], THREEFRY_ROTATION[0][3]);
        threefry_round(x, THREEFRY_ROTATION[1][0], THREEFRY_ROTATION[1][1], 
                          THREEFRY_ROTATION[1][2], THREEFRY_ROTATION[1][3]);
        threefry_round(x, THREEFRY_ROTATION[0][0], THREEFRY_ROTATION[0][1], 
                          THREEFRY_ROTATION[0][2], THREEFRY_ROTATION[0][3]);
        threefry_round(x, THREEFRY_ROTATION[1][0], THREEFRY_ROTATION[1][1], 
                          THREEFRY_ROTATION[1][2], THREEFRY_ROTATION[1][3]);
        
        /* Key injection */
        unsigned int inj_round = (round / 4) + 1;
        if (inj_round == 1) {
            x.x += k.y;
            x.y += k.z;
            x.z += k.w;
            x.w += ks4 + inj_round;
        } else if (inj_round == 2) {
            x.x += k.z;
            x.y += k.w;
            x.z += ks4;
            x.w += k.x + inj_round;
        } else if (inj_round == 3) {
            x.x += k.w;
            x.y += ks4;
            x.z += k.x;
            x.w += k.y + inj_round;
        } else if (inj_round == 4) {
            x.x += ks4;
            x.y += k.x;
            x.z += k.y;
            x.w += k.z + inj_round;
        }
    }
    
    /* Final key injection */
    x.x += k.x;
    x.y += k.y;
    x.z += k.z;
    x.w += k.w + 5;
    
    uint4x32_t result;
    result.v[0] = x.x;
    result.v[1] = x.y;
    result.v[2] = x.z;
    result.v[3] = x.w;
    return result;
}|},
      [ "uint4x32_t"; "THREEFRY_C240"; "threefry_round"; "THREEFRY_ROTATION" ] );
    ( "arrayjit_threefry4x32_light",
      {|__device__ uint4x32_t arrayjit_threefry4x32_light(uint4x32_t key, uint4x32_t counter) {
    uint4 x = make_uint4(counter.v[0], counter.v[1], counter.v[2], counter.v[3]);
    uint4 k = make_uint4(key.v[0], key.v[1], key.v[2], key.v[3]);
    
    /* Compute ks[4] */
    unsigned int ks4 = k.x ^ k.y ^ k.z ^ k.w ^ THREEFRY_C240;
    
    /* Initial key injection */
    x.x += k.x;
    x.y += k.y;
    x.z += k.z;
    x.w += k.w;
    
    /* Only 2 rounds for light version */
    threefry_round(x, THREEFRY_ROTATION[0][0], THREEFRY_ROTATION[0][1], 
                      THREEFRY_ROTATION[0][2], THREEFRY_ROTATION[0][3]);
    threefry_round(x, THREEFRY_ROTATION[1][0], THREEFRY_ROTATION[1][1], 
                      THREEFRY_ROTATION[1][2], THREEFRY_ROTATION[1][3]);
    
    /* Final key injection after round 2 */
    x.x += k.y;
    x.y += k.z;
    x.z += k.w;
    x.w += ks4 + 1;
    
    uint4x32_t result;
    result.v[0] = x.x;
    result.v[1] = x.y;
    result.v[2] = x.z;
    result.v[3] = x.w;
    return result;
}|},
      [ "uint4x32_t"; "THREEFRY_C240"; "threefry_round"; "THREEFRY_ROTATION" ] );
    ( "arrayjit_threefry4x32",
      {|__device__ uint4x32_t arrayjit_threefry4x32(uint4x32_t key, uint4x32_t counter) {
    /* Default to light version */
    return arrayjit_threefry4x32_light(key, counter);
}|},
      [ "uint4x32_t"; "arrayjit_threefry4x32_light" ] );
  ]
