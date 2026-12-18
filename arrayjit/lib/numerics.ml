open Base

(** Numerics policy (gh-ocannl-478's "option 3" knob): compute-precision decisions that change
    results, so they are chosen by the user — via the global config or {!set_policy} — never by the
    optimizer. Storage precisions live on tensor nodes ({!Tnode.t.storage_prec}); this record
    governs how computations over those storages are carried out. It must be identical across
    sibling autotune candidates: candidate schedules compete on speed, never on numerics (the
    bitwise-parity discipline of the tensorized twins depends on it).

    The record is deliberately open-ended — later compute-precision questions (fast-math
    transcendentals, accumulation widths, fp8 format selection per tensor class, gh-ocannl-492) land
    here rather than growing ad-hoc booleans elsewhere. *)

(** The fp16 compute/accumulator mode (gh-ocannl-680, refining gh-ocannl-516's boolean).

    - [Fp16_auto] (the default): each backend's own resolution, the backend's [fp16_auto_wide]
      constant read through {!fp16_accum_wide}. On the CPU backends f16 computes in f32 (under
      {!field-narrow_compute_f32}). CUDA and HIP resolve it WIDE since gh-ocannl-2195 (as
      [Fp16_wide]: [Cuda_mma.fp16_auto_wide], [Hip_mma.fp16_auto_wide]): their f16-accumulate tensor
      units narrow per 16-deep block (sm_120) or per ordered pair (gfx1151) where a storage-width
      serial loop narrows per step (gh-ocannl-2151's census), so under a narrow default a value
      depended on which schedule the tuner crowned. Metal keeps storage residency
      ([Metal_mma.fp16_auto_wide]): both its f16 tile and its serial loop are per-step half FMAs,
      bitwise equal. The resolution is per BACKEND: do not write code that assumes [Fp16_auto]
      equals either explicit mode — ask the backend's [accum_prec]/seeding instead.
    - [Fp16_wide] (config [false]): f16 reduction accumulators reside in f32 on every backend,
      narrowing once per nest — the strict cross-backend-uniform semantics. Backends whose
      tensor-unit f16 legs cannot accumulate f32 in the required emission scope
      ({!Backend_intf.mma_capability.mma_f16_wide_acc_scopes} omits it) have those uniform-f16 mma
      seeds withheld, per the gh-ocannl-545 seeding-vs-emission discipline — widening only the
      serial legs would restore the schedule-dependent width gh-ocannl-663 removed. Metal advertises
      both scopes since gh-ocannl-837 through mixed [simdgroup_matrix] accumulation and boundary
      conversion.
    - [Fp16_narrow] (config [true]): compute fp16 in fp16 on CPU targets that have native 16-bit
      arithmetic (ARMv8.2-FP16, AVX512-FP16) — gh-ocannl-516's opt-in, trading fp16's 10-bit
      mantissa and 65504 range for a doubled lane count. On targets that merely promote to float it
      is ignored (costs accuracy for no speed). On the GPU backends it keeps storage-width f16
      accumulators and the f16-accumulate tensor-unit arms — on CUDA and HIP not schedule-uniformly,
      since those arms narrow at different points from the serial loop (gh-ocannl-2195). An explicit
      request: every backend honors it, HIP's gfx11 f16-accumulate WMMA included.
    - [Fp16_prefer_narrow] (config [prefer_narrow]; gh-ocannl-2233): [Fp16_narrow] wherever the
      backend admits the narrow side as a trade, the backend's own [Fp16_auto] where it floors it
      (its [fp16_narrow_floored] constant, read through {!fp16_resolve}). It is what the
      [performance] and [approximate] profiles name. HIP floors it: gfx11's f16-accumulate WMMA
      misses a whole-output checksum by 7% (k = 1024) and 82% (k = 2048) on gfx1151 and runs 3-5x
      slower than the wide arm on gfx1102, so no profile wants it there; CUDA, Metal and the CPU
      backends resolve it as [Fp16_narrow]. *)
type fp16_mode = Fp16_auto | Fp16_narrow | Fp16_wide | Fp16_prefer_narrow
[@@deriving sexp, compare, equal, enumerate]

(** The parse of the [fp16_arithmetic] setting: [auto], [prefer_narrow], or a boolean ([true] is
    {!Fp16_narrow}, [false] {!Fp16_wide}); case and surrounding blanks ignored. Raises
    [Invalid_argument] on anything else. *)
let fp16_mode_of_string s =
  match String.lowercase (String.strip s) with
  | "auto" -> Fp16_auto
  | "prefer_narrow" -> Fp16_prefer_narrow
  | s -> (
      try
        if Utils.bool_of_config_string ~arg_name:"fp16_arithmetic" s then Fp16_narrow else Fp16_wide
      with Invalid_argument _ ->
        invalid_arg
          ("ocannl_fp16_arithmetic setting should be auto, prefer_narrow, true or false; found: "
         ^ s))

(** What [mode] means on a backend that floors the narrow side of the profiles' request exactly when
    [narrow_floored]: {!Fp16_prefer_narrow} becomes the backend's {!Fp16_auto} there and
    {!Fp16_narrow} elsewhere; every other mode is itself (gh-ocannl-2233). *)
let fp16_resolve ~narrow_floored = function
  | Fp16_prefer_narrow -> if narrow_floored then Fp16_auto else Fp16_narrow
  | (Fp16_auto | Fp16_narrow | Fp16_wide) as mode -> mode

(** The fp16 mode the built-in profile [name]'s payload states ([Utils.profile_payloads]), through
    {!fp16_mode_of_string}; [None] when the payload leaves [fp16_arithmetic] unset. Raises
    [Invalid_argument] on a name no built-in profile has. *)
let fp16_mode_of_profile name =
  match List.Assoc.find Utils.profile_payloads name ~equal:String.equal with
  | None -> invalid_arg ("Numerics.fp16_mode_of_profile: no built-in profile " ^ name)
  | Some text ->
      let payload =
        Utils.parse_config_lines ~source:("the built-in profile " ^ name) (String.split_lines text)
      in
      Option.map
        (List.Assoc.find payload ~equal:String.equal "fp16_arithmetic")
        ~f:fp16_mode_of_string

(** The bf16 accumulator mode (gh-ocannl-838), the same three-way shape as {!fp16_mode} so the
    policy surface stays one shape for both 16-bit float formats.

    - [Bf16_auto] (the default): each backend's own resolution. The CPU backends compute bf16 in f32
      (under {!field-narrow_compute_f32}), CUDA's bf16 accumulators are f32 structurally (NVIDIA has
      no bf16 accumulate), HIP resolves WIDE since gh-ocannl-1051 (as [Bf16_wide]: gfx11's
      bf16-accumulate WMMA is not exactly rounded and drifts grossly over long reductions, and the
      f32 arm was measured at most ~8% slower on tensorized GEMM cells; [Hip_mma.bf16_accum_wide]),
      and so does Metal since gh-ocannl-2029 ([Metal_mma.bf16_accum_wide]: its uniform-bf16
      [simdgroup_matrix] accumulate narrows once per 8-deep k block where a storage-width serial
      loop narrows per step, so only the wide pair is bitwise schedule-uniform). Like [Fp16_auto]
      this retains latitude per backend: do not write code that assumes it equals [Bf16_narrow] —
      ask the backend's [accum_prec]/seeding instead.
    - [Bf16_wide] (config [false]): bf16 reduction accumulators reside in f32 on every backend,
      narrowing once per nest — the rounding of the narrowing alone, where gfx11's bf16-accumulate
      WMMA loses about a bf16 ulp at the partial-sum scale. As for [Fp16_wide], backends whose
      uniform-bf16 tensor-unit arm cannot accumulate f32 in the required emission scope
      ({!Backend_intf.mma_capability.mma_bf16_wide_acc_scopes} omits it) have those seeds withheld
      (gh-ocannl-545's seeding-vs-emission discipline). HIP swaps its rocWMMA arm to an f32
      accumulator fragment with a converted [d] boundary (both scopes); CUDA's arm is already wide
      in both (the fragment scope since gh-ocannl-1063, under every policy); Metal swaps its
      [simdgroup_matrix] arm to a float accumulator over bfloat operands with a converted [d]
      boundary (both scopes, gh-ocannl-923).
    - [Bf16_narrow] (config [true]): the narrow side of the trade wherever a backend offers one. No
      target has native general bf16 arithmetic, so it resolves as [Bf16_auto] everywhere except HIP
      and Metal, where it keeps the bf16-accumulate tensor-unit arm and storage-width serial
      accumulators that [Bf16_auto] resolved to before gh-ocannl-1051 (HIP) and gh-ocannl-2029
      (Metal: there the narrow tile and the narrow serial loop round at different points, so a
      tensorized schedule changes values under this mode). It is what the [approximate] profile
      names, which is how that profile kept the narrow side when auto moved. *)
type bf16_mode = Bf16_auto | Bf16_narrow | Bf16_wide [@@deriving sexp, compare, equal, enumerate]

(* The parse of the [bf16_arithmetic] setting: [auto] or a boolean ([true] is [Bf16_narrow], [false]
   [Bf16_wide]), case and surrounding blanks ignored, as {!fp16_mode_of_string}. Anything else is
   refused as a boolean would be. *)
let bf16_mode_of_string s =
  match String.lowercase (String.strip s) with
  | "auto" -> Bf16_auto
  | s ->
      if Utils.bool_of_config_string ~arg_name:"bf16_arithmetic" s then Bf16_narrow else Bf16_wide

type t = {
  tf32_matmuls : bool;
      (** Allow tensor-core matmuls over uniform-f32 operands to compute in tf32 on backends with a
          tf32 tile shape (CUDA sm_80+): f32's exponent range with a 10-bit mantissa, accumulation
          in f32. Off by default — opt-in like PyTorch's [allow_tf32], because enabling it silently
          changes numerics. Metal ([simdgroup_float8x8] is genuine f32) and HIP (RDNA WMMA has no
          tf32-like shape) are unaffected. *)
  narrow_compute_f32 : bool;
      (** Run the arithmetic over narrow-float storage (bf16, fp16, fp8) in f32 on backends that
          have no native narrow arithmetic — the CPU backends, where every narrow operator is an
          explicit widen/op/narrow round-trip anyway (gh-ocannl-517). Storage stays narrow: reads
          widen once at the load, the result narrows once at the store, and the intermediates of an
          assignment keep f32 mantissa instead of being rounded per operator. That is both the
          faithful reading of "16-bit storage with f32 compute" and what makes the vectorized
          renderings — which are f32/f64 shaped — reachable for narrow-storage kernels.

          The store is an actual one: a virtual narrow node has none, so its arithmetic stays at
          compute precision past the node, and placement can decide the value where this policy
          makes compute wider than storage (gh-ocannl-1965, docs/precision_inference.md). Turning
          this off restores per-operator arithmetic and leaves accumulators to their own settings.

          A reduction accumulator is such an intermediate (gh-ocannl-639): every rendering of an
          accumulation nest — the plain serial fallback included — holds the accumulator at the
          resolved compute precision across the whole nest and narrows it once at the store, so the
          effective accumulation width is this policy's, never a property of which schedule happened
          to place the accumulator in a register. (Narrowing POINTS beyond that single one remain a
          property of a schedule's reduction structure: a k-blocked schedule stores
          storage-precision partials at its block boundaries by construction.)

          On by default: it strictly increases accuracy relative to per-operator rounding and is the
          precondition for narrow storage being a speedup rather than a pessimization on CPU. Turn
          it off to recover the pre-gh-517 semantics, where every operator rounds to the target
          node's storage precision.

          The GPU backends' {e compute} precision is unaffected either way — they have native 16-bit
          types and arithmetic, so pointwise narrow arithmetic computes where it stores. Their
          reduction-{e accumulator} residency follows the tensor-unit formats (gh-ocannl-663):
          CUDA's bf16 mma legs hold f32 per-lane registers, so its serial bf16 legs widen to match,
          and fp8 — which has an accumulator format on no backend — takes f32 residency everywhere;
          bf16 on HIP (gh-ocannl-1051) and on Metal (gh-ocannl-2029) resides in f32 under
          {!Bf16_auto} too, with their tiles' f32 accumulator arms, and keeps storage residency only
          under {!Bf16_narrow} — on Metal not schedule-uniformly, since the narrow
          [simdgroup_matrix] accumulate narrows per 8-deep k block, not per step. f16 residency is
          {!field-fp16_arithmetic}'s question and wide bf16 residency {!field-bf16_arithmetic}'s,
          not this knob's (gh-ocannl-680, gh-ocannl-838). This knob reaches the GPU accumulators
          only where per-step narrowing can be restored SCHEDULE-UNIFORMLY: fp8 on CUDA and HIP
          (nothing tensorizes fp8 destinations). CUDA's bf16 residency is structural — the mma
          accumulate is hardware-f32, so narrowing only the serial legs would resurrect the
          schedule-dependent width — and so is Metal's fp8 one: MSL has no fp8 type, every fp8
          computation there runs in f32 ([Metal_backend]'s [compute_prec]). *)
  fp16_arithmetic : fp16_mode;
      (** How f16 computes and accumulates, per {!fp16_mode} (gh-ocannl-680). The narrow request is
          fp16-specific because fp16 is the one narrow format a CPU can execute natively — bf16 has
          no C type and no general ARM/x86 arithmetic, and stays emulated by design. The asymmetry
          with {!narrow_compute_f32} is deliberate: computing in fp16 trades accuracy for
          throughput, while widening to f32 trades nothing — which is also why [Fp16_auto] rather
          than [Fp16_narrow] is the default, and why the narrow request only takes effect where the
          target's arithmetic is genuinely 16-bit
          ({!Ir.Backend_intf.hardware_limits.native_fp16_arithmetic}). *)
  bf16_arithmetic : bf16_mode;
      (** How bf16 accumulates, per {!bf16_mode} (gh-ocannl-838). bf16 COMPUTE needs no knob: no
          target has native bf16 arithmetic, so {!field-narrow_compute_f32} already decides it. *)
}
[@@deriving sexp, compare, equal, enumerate]

let default () =
  {
    tf32_matmuls = Utils.get_global_flag ~default:false ~arg_name:"tf32_matmuls";
    narrow_compute_f32 = Utils.get_global_flag ~default:true ~arg_name:"narrow_compute_f32";
    fp16_arithmetic =
      fp16_mode_of_string (Utils.get_global_arg ~default:"auto" ~arg_name:"fp16_arithmetic");
    bf16_arithmetic =
      bf16_mode_of_string (Utils.get_global_arg ~default:"auto" ~arg_name:"bf16_arithmetic");
  }

(** A stable, exhaustive rendering of a policy, for cache keys and digests (gh-ocannl-568). Derived
    from the sexp rather than spelled out field by field, so a knob added to this deliberately
    open-ended record enters every fingerprint by construction — the failure mode being guarded
    against is precisely a policy field that a cache key forgot about. *)
let fingerprint p = Sexp.to_string (sexp_of_t p)

(* Private atomic cell so every policy override flows through {!set_policy} and advances
   {!Utils.settings_generation} (gh-ocannl-2919). *)
let policy : t option Atomic.t = Atomic.make None

(** The current policy; reads and caches the global configuration on first use without advancing the
    settings generation. [default ()] runs outside any lock because it acquires
    [Utils.global_args_lock]. *)
let get () =
  match Atomic.get policy with
  | Some p -> p
  | None -> (
      let p = default () in
      ignore (Atomic.compare_and_set policy None (Some p) : bool);
      match Atomic.get policy with Some p -> p | None -> p)

(** Programmatic override, e.g. per-experiment toggles from training scripts. Call before
    compilation; routines already compiled keep the numerics they were compiled with. Advances
    {!Utils.settings_generation} atomically with the update. *)
let set_policy p = Utils.with_settings_mutation (fun () -> Atomic.set policy (Some p))

(** Whether f16 reduction accumulators reside in f32 under [mode] on a backend whose {!Fp16_auto}
    resolves wide exactly when [auto_wide] and which floors {!Fp16_prefer_narrow} exactly when
    [narrow_floored]: always under {!Fp16_wide} (gh-ocannl-680), never under {!Fp16_narrow},
    [auto_wide] under {!Fp16_auto} (gh-ocannl-2195), and {!Fp16_prefer_narrow} as {!fp16_resolve}
    maps it (gh-ocannl-2233). The pure form, for callers judging an explicit policy
    ([Backend_intf.advertises_mma_format_in_scope]). *)
let rec fp16_mode_accum_wide ~auto_wide ~narrow_floored mode =
  match mode with
  | Fp16_wide -> true
  | Fp16_auto -> auto_wide
  | Fp16_narrow -> false
  | Fp16_prefer_narrow as m ->
      fp16_mode_accum_wide ~auto_wide ~narrow_floored (fp16_resolve ~narrow_floored m)

(** {!fp16_mode_accum_wide} under the current policy. Consulted by every backend's [accum_prec] and
    mma arm table, each passing its own [fp16_auto_wide] constant, and by the mma accumulator-scope
    gate in [Sketch_families.wide_acc_withholding], which reads the same constant from
    [Backend_intf.mma_capability.mma_f16_auto_wide] — one predicate on both sides of the
    gh-ocannl-545 seam, so seeding and emission cannot drift apart on which f16 sites tensorize. *)
let fp16_accum_wide ~auto_wide ~narrow_floored () =
  fp16_mode_accum_wide ~auto_wide ~narrow_floored (get ()).fp16_arithmetic

(** Whether the current policy is {!Bf16_wide}: bf16 reduction accumulators reside in f32 on every
    backend (gh-ocannl-838). The bf16 twin of {!fp16_accum_wide}, consulted on both sides of the
    same seam: every backend's [accum_prec] and [mma] arm table, and the seeding gate in
    [Sketch_families]. HIP and Metal widen under [Bf16_auto] too (gh-ocannl-1051, gh-ocannl-2029),
    through their own [Hip_mma.bf16_accum_wide] and [Metal_mma.bf16_accum_wide]; the seeding gate
    needs no twin of them, because the gate only withholds scopes missing from
    [mma_bf16_wide_acc_scopes] and both advertise both. *)
let bf16_accum_wide () =
  match (get ()).bf16_arithmetic with Bf16_wide -> true | Bf16_auto | Bf16_narrow -> false

(** The compute precision the CPU backends resolve a storage precision to under the current policy:
    fp16 stays fp16 only where {!field-fp16_arithmetic} requests it ([Fp16_narrow]) AND the target's
    arithmetic is genuinely 16-bit (gh-ocannl-516); every other narrow float computes in f32 under
    {!field-narrow_compute_f32} (gh-ocannl-517); everything else is itself. The single source of
    truth shared by [Cc_backend.compute_prec] (emission) and autotune's sketch seeding (the
    candidate pre-filter and the packed-[Stage] tile precisions, gh-ocannl-575) — the gh-ocannl-545
    lesson: when seeding and emission can disagree about a gate, candidates get timed under labels
    their rendering does not honor. *)
let cpu_compute_prec ~native_fp16_arithmetic (prec : Ops.prec) : Ops.prec =
  match prec with
  | Ops.Half_prec _
    when (match fp16_resolve ~narrow_floored:false (get ()).fp16_arithmetic with
           | Fp16_narrow -> true
           | _ -> false)
         && native_fp16_arithmetic ->
      prec
  | _ when Ops.is_narrow_float prec && (get ()).narrow_compute_f32 -> Ops.single
  | _ -> prec

(** The accumulator residency the CPU backends resolve a storage precision to: {!cpu_compute_prec},
    except that {!Fp16_wide}'s contract — f32 f16-accumulators on every backend, unconditionally —
    holds even where [narrow_compute_f32 = false] leaves the f16 {e compute} at storage width
    (gh-ocannl-680), and {!Bf16_wide}'s likewise for bf16 (gh-ocannl-838). Like {!cpu_compute_prec}
    this is the single source of truth shared by [Cc_backend.accum_prec] (emission) and autotune's
    sketch seeding: where the two diverge, a C-tile rendering cannot honor the residency and both
    the emission ([C_syntax.try_register_tile]) and the seeding pre-filter must decline (Codex P1
    round 1 on staging PR #477). *)
let cpu_accum_prec ~native_fp16_arithmetic (prec : Ops.prec) : Ops.prec =
  match prec with
  | Ops.Half_prec _ when fp16_accum_wide ~auto_wide:false ~narrow_floored:false () -> Ops.single
  | Ops.Bfloat16_prec _ when bf16_accum_wide () -> Ops.single
  | _ -> cpu_compute_prec ~native_fp16_arithmetic prec
