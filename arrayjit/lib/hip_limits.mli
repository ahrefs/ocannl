(** Pure HIP device-class classification and cost-model advisory rate selection, extracted from
    [Hip_backend] so that multi-device combinations (including mixed integrated+discrete hosts not
    present in the hardware fleet) can be pinned without the [hipjit] toolkit or hardware
    ([test/operations/hip_ranking_rates], gh-ocannl-2532). *)

type device_summary = {
  integrated : bool;
  gcn_arch_name : string;
  warp_size : int;
  multiprocessor_count : int;
  max_threads_per_multiprocessor : int;
  shared_mem_per_multiprocessor : int;
}
[@@deriving sexp_of, equal]
(** The attributes of one HIP device that its class is decided from, as the driver reports them. The
    last three size its workgroup residency ({!Device_description.hip_device_workgroup_residency})
    and no ranking rate reads them. *)

val is_rdna_wave32 : device_summary -> bool
(** Whether a single HIP device is an RDNA3/RDNA3.5+ (gfx11/gfx12) wave32 part. Tile-MMA
    eligibility, the ranking rates and {!Device_description.hip_device_workgroup_residency} all ask
    this function, so that an architecture is added to all of them at once (gh-ocannl-3190). *)

val all_rdna_wave32 : device_summary array -> bool
(** Whether a device set is non-empty and {!is_rdna_wave32} throughout. *)

type ranking_rates = {
  cache_capacity : int option;
  cache_rate : float option;
  scalar_rate : float option;
  dram_rate : float option;
  saturation_threads : int option;
  sector_rate : float option;
  workgroup_capacity : int option;
  copy_rate : float option;
  idle_rate : float option;
  shared_rate : float option;
  lane_width : int option;
  sync_rate : float option;
}
[@@deriving sexp_of, equal]
(** The device-class and RDNA-wave32 ranking-rate fields [Hip_backend] populates in
    {!Device_description.type-untimed_limits}. *)

val ranking_rates : wave:int -> device_summary array -> ranking_rates
(** Advisory cost-model ranking rates for a HIP host's device set at wavefront width [wave]. Pure
    unified (all integrated) and pure discrete (all non-integrated) RDNA wave32 hosts receive their
    calibrated rates; mixed integrated+discrete hosts take the discrete base class
    ([cache_capacity], [cache_rate], [scalar_rate], [dram_rate], [saturation_threads]) and physical
    [workgroup_capacity], while leaving [sector_rate], [copy_rate], [idle_rate], [shared_rate], and
    [lane_width] unset so an integrated GPU is never moved by discrete staging or register-reuse
    rates. *)

(** {1 Private (scratch) memory (gh-ocannl-533, gh-ocannl-1313)} *)

val declared_frame_limit_bytes : int
(** The bytes of thread-private arrays a kernel may declare: the frame LLVM AMDGPU compiles, less a
    reserve for what else the frame holds. Published as
    {!Device_description.hardware_limits.max_thread_private_bytes}. *)

val scratch_total_cap_bytes : int
(** The scratch the runtime backs for one device. *)

val scratch_allocated_per_work_item : int -> int
(** A kernel's private bytes per work-item rounded up to the runtime's allocation granule. *)

val scratch_limit_per_work_item : resident_threads:int -> int option
(** The most {!scratch_allocated_per_work_item} may be for a launch on a device holding
    [resident_threads] work-items at full occupancy, whatever the grid launched. [None] where the
    device reports no usable occupancy: nothing is refused there. *)
