(* CUDA builtin code split into (key, definition, dependencies) triples for filtering, in prelude
   order: the groups shared with HIP ([Builtins_cuda_like]), with CUDA's own entries between
   them. *)
let builtins =
  let open Builtins_cuda_like in
  let prefix = "__nv_" in
  operator_builtins @ float_vector_types
  @ [
      ( "ocannl_shfl_xor",
        (* Butterfly warp shuffle for the [Workgroup_reduce] warp-shuffle rendering (gh-ocannl-462).
           The full mask is sound because the rendering requires the reduce axis to cover whole
           warps of the block's .x dimension, so every lane reaches the call. *)
        {|__device__ __forceinline__ float ocannl_shfl_xor(float v, int lane_mask) {
  return __shfl_xor_sync(0xffffffffu, v, lane_mask);
}
__device__ __forceinline__ double ocannl_shfl_xor(double v, int lane_mask) {
  return __shfl_xor_sync(0xffffffffu, v, lane_mask);
}|},
        [] );
      (* Asynchronous global->shared staging copies for software-pipelined tiles (gh-ocannl-487
         phase 2; [C_syntax_config.async_copy]). sm_80+; the [cp.async.] PTX instruction text in the
         definitions serves as [gpu_arch_options]' arch-floor marker — it exists in the source
         exactly when a definition was actually prepended. Inline PTX rather than <cuda_pipeline.h>
         so nvrtc needs no extra headers; [cvta.to.shared] inside the asm avoids relying on
         [__cvta_generic_to_shared]'s availability. 4- and 8-byte element copies only — the
         alignment plain shared declarations guarantee; a 16-byte [.cg] variant returns when a
         rendering guarantees 16-byte-aligned destinations (Codex P2 on PR #317). The "memory"
         clobbers pin the copies and the wait against compiler reordering of shared/global accesses.
         One entry PER emitted name — the entry key is both the usage filter and the identifier
         blacklist ([C_syntax.builtin_idents]), so a multi-name entry would leave the unlisted names
         open to shadowing by label-derived identifiers (Codex P2 on PR #317, round 2). *)
      ( "ocannl_cp_async4",
        {|__device__ __forceinline__ void ocannl_cp_async4(void *dst_shared, const void *src_global) {
  asm volatile(
      "{\n\t"
      ".reg .u64 ocannl_cpa_d;\n\t"
      "cvta.to.shared.u64 ocannl_cpa_d, %0;\n\t"
      "cp.async.ca.shared.global [ocannl_cpa_d], [%1], 4;\n\t"
      "}"
      :
      : "l"(dst_shared), "l"(src_global)
      : "memory");
}|},
        [] );
      ( "ocannl_cp_async8",
        {|__device__ __forceinline__ void ocannl_cp_async8(void *dst_shared, const void *src_global) {
  asm volatile(
      "{\n\t"
      ".reg .u64 ocannl_cpa_d;\n\t"
      "cvta.to.shared.u64 ocannl_cpa_d, %0;\n\t"
      "cp.async.ca.shared.global [ocannl_cpa_d], [%1], 8;\n\t"
      "}"
      :
      : "l"(dst_shared), "l"(src_global)
      : "memory");
}|},
        [] );
      (* Completes ALL prior copies of the calling thread, committed or not (PTX: wait_all =
         commit_group + wait_group 0), so the emission needs no commit bookkeeping at the depth-2
         single-step lookahead; deeper pipelines would switch to commit_group/wait_group N. *)
      ( "ocannl_cp_async_wait_all",
        {|__device__ __forceinline__ void ocannl_cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" : : : "memory");
}|},
        [] );
    ]
  @ integer_vector_types
  @ [ bfloat16x8_t ~prefix ]
  @ unsigned_and_narrow_vector_types ~prefix
  @ uniform_draws ~prefix
  @ [ uint4x32_to_u8_uniform_vec; uint4x32_to_fp8_uniform_vec ]
  @ wide_uniforms_lanes_and_counters ~prefix
