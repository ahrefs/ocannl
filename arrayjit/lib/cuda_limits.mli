(** CUDA's device-class limits and cost-model rates, extracted from [Cuda_backend] as {!Hip_limits}
    is from [Hip_backend], so that they are read and pinned without the [cudajit] toolkit or a
    device ([test/operations/gpu_class_limits]). *)

val class_limits : cc:int -> Device_description.hardware_limits
(** The part of [Cuda_backend]'s [hardware_limits] that no device attribute answers, for attached
    devices of minimum compute capability [cc]: the calibrated and class-typical constants, and the
    tensor-core descriptor and peaks of {!Cuda_mma}. The queried fields
    ([max_threads_per_workgroup], [max_workgroup_memory_bytes], [workgroup_residency],
    [max_workgroup_dims], [max_grid_x], [max_resident_threads], [multiprocessors],
    [device_wavefronts]) and [codegen_tag], which is recomputed per call, are unset: the backend
    fills them. *)

val class_limits_with :
  max_resident_threads:int option ->
  multiprocessors:int option ->
  device_wavefronts:int option list ->
  cc:int ->
  Device_description.hardware_limits
(** {!class_limits} with the queried fields that are [Untimed]: the record seals those with the
    calibrated constants beside them, so the backend states them here. *)
