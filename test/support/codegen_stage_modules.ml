(** Modules that render, compile or dispatch lowered code, or build the cache identity itself.

    A key whose only reads live here is invisible to the canonical digest by construction.
    [schedule_cache.ml] belongs here for the same reason as the backends (Codex P2 on PR #337): it
    reads its keys while assembling the codegen component, downstream of the code the digest names,
    so a [Code_borne] classification of one of them would be wrong in the exact way
    [digest_completeness]'s check 3 exists to catch.

    Shared by [digest_completeness] (no key read here may be classified [Code_borne]) and
    [cache_key_agreement] (every key read here whose class promises an unchanged kernel must have
    oracle values in [emitted_flips] or a documented exemption in [emitted_exemptions] /
    [codegen_not_traced], even when that backend is not running; gh-ocannl-2440).

    Every other library module that reads a key is in {!other_readers}, and [digest_completeness]
    fails on a reader that is in neither list or in both (gh-ocannl-3181). A module that does one of
    the above and also serves lowering belongs here, unless it reads a key that is rightly
    [Code_borne]. Searching over schedules is none of the above, though it runs after lowering.
    {b Boundary.} The readers are those [Config_key_scan.keys_by_file] finds under [arrayjit/lib],
    [context], [lib] and [tensor]; which list a module belongs in is a judgment no check makes. *)

(** The cc backend's own modules: [cc_backend.ml] and those it is built on. A new one that reads a
    key goes here. *)
let cc_modules =
  [ "cc_toolchain.ml"; "cc_pool.ml"; "cc_identity.ml"; "cc_compile.ml"; "cc_backend.ml" ]

let modules =
  [
    (* What a compile reads around the emitters: aliasing and zero elision over the final kernels,
       the compiler options, the numerics policy, the index precision. *)
    "backends.ml";
    "compiler_options.ml";
    "numerics.ml";
    "ops.ml";
    "schedulers.ml";
    "schedule_outcome.ml";
    (* Lowering uses these three too, but the schedule transforms and the emitters call them on the
       code the digest already names. *)
    "affine.ml";
    "ll_accum.ml";
    "ll_scope.ml";
    "c_syntax.ml";
    "batch_compile.ml";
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
      "cuda_like_device.ml";
      "cuda_like_launch.ml";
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

(** The library modules that read configuration and are not in {!modules}, by the reason they are
    not. *)
let other_readers =
  [
    (* These build the tensors, shapes and assignments that are lowered. *)
    "assignments.ml";
    "operation.ml";
    "row.ml";
    "shape_error_text.ml";
    "tensor.ml";
    "tnode.ml";
    "train.ml";
    (* These lower, or choose placements for the lowering: the digest names the outcome. *)
    "ll_placement.ml";
    "ll_routine.ml";
    "ll_scatter.ml";
    "ll_simplify.ml";
    "memory_budget.ml";
    "online_softmax.ml";
    "online_softmax_core.ml";
    "online_softmax_fold.ml";
    "prefix_scan.ml";
    "winograd.ml";
    (* These search over schedules and placements. [digest_completeness]'s check 4 holds the
       search-shaping keys to [Autotune.tune]'s reach; that no key read here is [Code_borne] is not
       checked. *)
    "autotune_calibration.ml";
    "autotune_model.ml";
    "autotune_placement.ml";
    "autotune_ranking.ml";
    "autotune_replay.ml";
    "autotune_seeded.ml";
    "autotune_settings.ml";
    "autotune_timing.ml";
    "calibrate.ml";
    "placement_tuning.ml";
    "sketch_families.ml";
    "sketch_sites.ml";
    (* These resolve settings for every stage: what matters is where the value is used. *)
    "config.ml";
    "utils.ml";
    (* Host side only: artifact directories, printing, checkpoints, launch bindings and buffers. *)
    "PrintBox_utils.ml";
    "artifacts.ml";
    "context.ml";
    "ndarray_print.ml";
    "parallel.ml";
    "persistence.ml";
  ]
