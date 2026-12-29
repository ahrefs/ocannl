(* HIP builtin code split into (key, definition, dependencies) triples for filtering, in prelude
   order: the groups shared with CUDA ([Builtins_cuda_like]), with HIP's own entries between them.
   HIP's own are [ocannl_shfl_xor], which uses HIP's [__shfl_xor] (the [_sync] variants need opt-in
   on ROCm) with an explicit width of 32 so wave64 (CDNA) devices reduce the same 32-lane groups the
   codegen's [warp_size = 32] contract assumes; [htanh_approx], which hip_fp16.h does not provide;
   the wrappers that keep C's special values under [-ffast-math]; and the narrowing conversions. *)
let builtins =
  let open Builtins_cuda_like in
  let prefix = "__hip_" in
  Builtins_cc.integer_bfloat16_builtins ~dialect:`Cuda_like
  @ operator_builtins @ float_vector_types
  @ [
      ( "ocannl_shfl_xor",
        (* Butterfly warp shuffle for the [Workgroup_reduce] warp-shuffle rendering (gh-ocannl-462).
           The rendering requires the reduce axis to cover whole warps of the block's .x dimension,
           so every lane reaches the call. The explicit width of 32 matches the codegen's [warp_size
           = 32]: on wave64 (CDNA) devices, xor masks below 32 then stay within each 32-lane half of
           the wavefront, giving the same groups as on wave32. *)
        {|__device__ __forceinline__ float ocannl_shfl_xor(float v, int lane_mask) {
  return __shfl_xor(v, lane_mask, 32);
}
__device__ __forceinline__ double ocannl_shfl_xor(double v, int lane_mask) {
  return __shfl_xor(v, lane_mask, 32);
}|},
        [] );
    ]
  @ integer_vector_types
  @ unsigned_and_narrow_vector_types ~prefix
  @ [ bfloat16x8_t ~prefix ]
  @ [
      ( "htanh_approx",
        (* hip_fp16.h has no htanh/htanh_approx (unlike CUDA 12.8+); route through float. *)
        {|__device__ __forceinline__ __half htanh_approx(__half x) {
  return __float2half(tanhf(__half2float(x)));
}|},
        [] );
      (* gh-ocannl-1336: under [-ffast-math] ROCm's f32 [sinf]/[cosf] return a finite value for
         +-inf (0.974869 and 0.222781 on gfx1102), hiding an overflow upstream; every other special
         value, and all of [exp]/[log]/[exp2]/[log2]/[tanhf], stays IEEE. The non-finite input is
         classified by its bits and the NaN chosen as bits, in an integer select: [-ffast-math]
         keeps [-fno-honor-nans], under which a float compare against NaN, or a float select of a
         NaN constant, may fold away. *)
      ( "ocannl_sinf",
        {|__device__ __forceinline__ float ocannl_sinf(float x) {
  return __uint_as_float((__float_as_uint(x) & 0x7FFFFFFFu) >= 0x7F800000u ? 0x7FC00000u
                                                                         : __float_as_uint(sinf(x)));
}|},
        [] );
      ( "ocannl_cosf",
        {|__device__ __forceinline__ float ocannl_cosf(float x) {
  return __uint_as_float((__float_as_uint(x) & 0x7FFFFFFFu) >= 0x7F800000u ? 0x7FC00000u
                                                                         : __float_as_uint(cosf(x)));
}|},
        [] );
      (* gh-ocannl-1684: under [-ffast-math] hiprtc lowers [sqrtf], and [1.0f / sqrtf], to the
         hardware square root, which reads an f32 subnormal as the zero of its sign: [sqrt(2^-140)]
         is +0 and its reciprocal +inf on gfx1102, though AMDGPU's f32 denormals are otherwise kept.
         A subnormal, classified by its bits (zero exponent field, nonzero magnitude), is scaled by
         2^32 into the normal range and its root scaled back by 2^-16: powers of two, so the root is
         the correctly rounded one. A negative subnormal still gives NaN. *)
      ( "ocannl_sqrtf",
        {|__device__ __forceinline__ float ocannl_sqrtf(float x) {
  unsigned int bits = __float_as_uint(x);
  return ((bits & 0x7F800000u) == 0u && (bits & 0x7FFFFFFFu) != 0u)
             ? sqrtf(x * 4294967296.0f) * 1.52587890625e-05f
             : sqrtf(x);
}|},
        [] );
      (* gh-ocannl-1684: under [-ffast-math] ROCm's [fmodf] returns the signed zero of [x] where C
         returns NaN, for [fmod(+-0, +-0)] and [fmod(+-inf, +-inf)] on gfx1102. C's NaN domain -- a
         nonfinite dividend, a NaN modulus or a zero modulus -- is classified by the bits and the
         NaN chosen as bits in an integer select, as in [ocannl_sinf]. Do not delegate NaN
         propagation to ROCm: under fast math plus [-fhonor-nans], [fmod(x, NaN)] returned [x]
         (gh-ocannl-1909). *)
      ( "ocannl_fmodf",
        {|__device__ __forceinline__ float ocannl_fmodf(float x, float y) {
  return __uint_as_float(((__float_as_uint(x) & 0x7FFFFFFFu) >= 0x7F800000u
                          || (__float_as_uint(y) & 0x7FFFFFFFu) > 0x7F800000u
                          || (__float_as_uint(y) & 0x7FFFFFFFu) == 0u)
                             ? 0x7FC00000u
                             : __float_as_uint(fmodf(x, y)));
}|},
        [] );
      (* gh-ocannl-1730: ROCm's f64 [fmod] shares the defect, measured on gfx1102 -- the signed zero
         of [x] for [fmod(+-0, +-0)] and [fmod(+-inf, +-inf)] -- and takes the same fix. *)
      ( "ocannl_fmod",
        {|__device__ __forceinline__ double ocannl_fmod(double x, double y) {
  return __longlong_as_double(
      (((unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull) >= 0x7FF0000000000000ull
       || ((unsigned long long)__double_as_longlong(y) & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull
       || ((unsigned long long)__double_as_longlong(y) & 0x7FFFFFFFFFFFFFFFull) == 0ull)
          ? 0x7FF8000000000000ll
          : __double_as_longlong(fmod(x, y)));
}|},
        [] );
      (* gh-ocannl-1782: under [-ffast-math]'s [-fapprox-func], hiprtc lowers an f64 [x / y] to a
         reciprocal estimate refined by Newton steps -- NaN for every [x / +-0], [x / +-inf], [+-inf
         / y] and overflowing quotient on gfx1151 -- and under [-freciprocal-math] to [x * (1 / y)],
         which misrounds and overflows at a subnormal divisor. Neither flag can be dropped for f64
         alone: the approximation follows the function's ["approx-func-fp-math"] attribute, and
         hiprtc ignores [#pragma float_control] ("not supported on this target"). So this is LLVM's
         own correctly rounded f64 expansion ([SITargetLowering::LowerFDIV64]) written out in the
         target builtins, which no fast-math flag rewrites: both operands scaled clear of overflow
         and underflow, the reciprocal refined twice, the quotient corrected once, then unscaled,
         and the special cases (zeros, infinities, NaN) fixed up by [div_fixup]. Every f32 and half
         division keeps fast math's estimate. *)
      ( "ocannl_div_f64",
        {|__device__ __forceinline__ double ocannl_div_f64(double x, double y) {
  bool unused, scaled;
  double d = __builtin_amdgcn_div_scale(x, y, false, &unused);
  double n = __builtin_amdgcn_div_scale(x, y, true, &scaled);
  double r = __builtin_amdgcn_rcp(d);
  r = __builtin_fma(r, __builtin_fma(-d, r, 1.0), r);
  r = __builtin_fma(r, __builtin_fma(-d, r, 1.0), r);
  double q = n * r;
  double e = __builtin_fma(-d, q, n);
  return __builtin_amdgcn_div_fixup(__builtin_amdgcn_div_fmas(e, r, q, scaled), y, x);
}|},
        [] );
    ]
  @ uniform_draws ~prefix
  @ [ uint4x32_to_fp8_uniform_vec; uint4x32_to_u8_uniform_vec ]
  @ wide_uniforms_lanes_and_counters ~prefix
  @ [
      (* Emitted in place of a bare cast, unconditionally (gh-ocannl-647): ROCm's float-to-e5m2
         conversion returns values as large as 2^-14 for magnitudes around 4e-25 to 3.3e-24, where
         every other implementation returns zero — an out-of-range shift in
         [hip/amd_detail/amd_hip_fp8.h]'s [cast_to_f8], confined to four f32 exponents. Everything
         below half the smallest subnormal (2^-17) rounds to a signed zero anyway, so pre-rounding
         that range here is exact, not an approximation: outside the broken window the guard changes
         nothing at all — verified by sweeping all 2^32 float bit patterns against [single_to_fp8]
         on a gfx1151 (0 disagreements guarded, 67108862 unguarded). [copysignf] rather than [0.0f]
         because the sign of the zero is part of what the conversion is supposed to preserve.

         REMOVAL TRIGGER: https://github.com/ROCm/rocm-systems/issues/10591. When a ROCm release
         ships the fix, these two helpers and the [fp8_from_prec_fn] funnel in {!Hip_backend} can go
         back to the platform's own cast. There is deliberately no ROCm-version predicate here: no
         released version is known to be correct, so there would be nothing to name. *)
      ( "ocannl_single_to_fp8_uniform",
        {|__device__ __hip_fp8_e5m2 ocannl_single_to_fp8_uniform(float x) {
    float y = (fabsf(x) < 7.62939453125e-6f) ? copysignf(0.0f, x) : x;
    return (__hip_fp8_e5m2)(y);
}|},
        [] );
      (* The f64 source needs its own helper, not the one above: passing a double to a float
         parameter narrows at the call, and narrowing twice breaks ties the platform's own one-step
         cast gets right (gh-ocannl-648). The guard is otherwise identical — it must be
         semantics-preserving everywhere except ROCm's broken window, which for a double source is
         wider: the same sweep found 478 further inputs wrong, all of them f32-subnormal magnitudes
         (~4.5e-44 to 1.8e-43), and this guard covers those too. *)
      ( "ocannl_double_to_fp8_uniform",
        {|__device__ __hip_fp8_e5m2 ocannl_double_to_fp8_uniform(double x) {
    double y = (fabs(x) < 7.62939453125e-6) ? copysign(0.0, x) : x;
    return (__hip_fp8_e5m2)(y);
}|},
        [] );
      (* f64 to half and bfloat16 in one rounding (gh-ocannl-2075), as CUDA's [__double2half] and
         its bfloat16 conversion are: [hip_fp16.h] has no [__double2half], and a [(float)] on the
         way to [__float2half] rounds twice. The round-to-odd step is the C table's own template
         ({!Builtins_cc.double_to_single_round_odd_builtin}, where the argument is), in integer form
         because fast math makes a float comparison unreliable; the vendor's float conversion
         finishes it. *)
      Builtins_cc.double_to_single_round_odd_builtin ~dialect:`Cuda_like;
      ( "ocannl_double_to_half",
        {|__device__ __forceinline__ __half ocannl_double_to_half(double x) {
    return __float2half(double_to_single_round_odd(x));
}|},
        [ "double_to_single_round_odd" ] );
      ( "ocannl_double_to_bfloat16",
        {|__device__ __forceinline__ __hip_bfloat16 ocannl_double_to_bfloat16(double x) {
    return __float2bfloat16(double_to_single_round_odd(x));
}|},
        [ "double_to_single_round_odd" ] );
    ]
