(** Modules that render, compile or dispatch lowered code, or build the cache identity itself.

    A key whose only reads live here is invisible to the canonical digest by construction.
    [schedule_cache.ml] belongs here for the same reason as the backends (Codex P2 on PR #337): it
    reads its keys while assembling the codegen component, downstream of the code the digest names,
    so a [Code_borne] classification of one of them would be wrong in the exact way
    [digest_completeness]'s check 3 exists to catch.

    Shared by [digest_completeness] (no key read here may be classified [Code_borne]) and
    [cache_key_agreement] (every key read here whose class promises an unchanged kernel must have
    oracle values in [emitted_flips] or a documented exemption in [emitted_exemptions] /
    [codegen_not_traced], even when that backend is not running; gh-ocannl-2440). *)

(** The cc backend's own modules: [cc_backend.ml] and those it is built on. A new one that reads a
    key goes here. *)
let cc_modules =
  [ "cc_toolchain.ml"; "cc_pool.ml"; "cc_identity.ml"; "cc_compile.ml"; "cc_backend.ml" ]

let modules =
  [
    "c_syntax.ml";
    (* A key read in a module split out of [c_syntax.ml], such as [grid_policy.ml], is just as
       invisible to the digest as one read in [c_syntax.ml]. *)
    "c_identifiers.ml";
    "codegen_probes.ml";
    "source_tokens.ml";
    "vector_spelling.ml";
    "grid_policy.ml";
    "parallel_grid.ml";
  ]
  @ cc_modules
  @ [
      "cuda_backend.ml";
      "cuda_like_config.ml";
      (* CUDA's arm tables and descriptor, extracted from cuda_backend.ml (gh-ocannl-1214). *)
      "cuda_mma.ml";
      "hip_backend.ml";
      "hip_mma.ml";
      "metal_backend.ml";
      "metal_mma.ml";
      "metal_runner.ml";
      "schedule.ml";
      "schedule_cache.ml";
      "schedule_transforms.ml";
      "schedule_presets.ml";
      "schedule_fission.ml";
      (* The analysis cache uses this walk during lowering too. A key read only while rendering the
         digest cannot be carried by the code being digested. *)
      "canonical_render.ml";
      "ll_print.ml";
      "serial_workgroup.ml";
    ]
