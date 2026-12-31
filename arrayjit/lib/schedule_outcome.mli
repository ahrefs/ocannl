type phase =
  | Lowering
      (** The first compile stage (gh-ocannl-852): a program lowered and optimized, before any
          schedule transform sees it. Compile-side, like [Transform], which is where its failures
          were reported while the stages were one call. *)
  | Transform
  | Hardware_limits
  | Backend_codegen
  | Backend_compile
  | Backend_link
  | Preflight
      (** [Context.check_launch_bindings]: the per-candidate part of a launch's pre-dispatch
          validation — out-of-range static bindings. It precedes [Ir.Task.run], so [classify_raw]
          never makes one fatal (gh-ocannl-564): nothing was dispatched, the failure is the caller's
          to fix and retry, and the lineage stays usable. Inside a [Launch]-tagged boundary it was
          instead unattributable, hence fatal, hence a condemned lineage for a one-line user
          mistake.

          Deliberately NOT the lineage-wide part ([Context.check_lineage_runnable]: poisoned
          lineage, uninitialized inputs, unexecuted dependencies), which a search raises outside
          this region — it fails every candidate at once, so containing it would report a completed
          search that timed nothing (gh-ocannl-569). *)
  | Launch
  | Sync
[@@deriving sexp_of, compare, equal]

(** What a {!Resource_exceeded} candidate asked too much of. One variant per launch dimension,
    although the [.y]/[.z] grid pair shares the single {!Backend_intf.max_grid_yz} cap and the
    workgroup triple shares one {!Backend_intf.max_workgroup_dims} array: the dimensions are shrunk
    by different knobs — an over-[.y] grid by coarsening the row blocking, an over-[.z] grid by
    keeping batch loops serial, an over-[.z] workgroup by re-tiling the outermost annotated thread
    loop — and this is the rejection key an autotune search groups declines under ({!key_of_cause}).
    The limit is shared where it is one hardware fact; the resource is distinct because it is a
    schedule-side dimension.

    {!Workgroup_x_extent} / {!Workgroup_y_extent} / {!Workgroup_z_extent} are per-dimension and
    therefore not implied by {!Workgroup_threads}, which caps only the thread {e product}: on CUDA a
    [2 x 2 x 128] workgroup is 512 threads (legal) with a [.z] of 128 against a cap of 64
    (gh-ocannl-679).

    {!Device_memory} is the one resource that is not a launch dimension: the device refused a buffer
    allocation ({!Device_memory_exhausted}, gh-ocannl-1326). Its [requested] is the bytes of the
    allocation the driver refused, its [limit] the driver's free bytes read right after the refusal
    ([None] where the backend cannot read them). *)
type resource =
  | Workgroup_threads
  | Workgroup_memory
  | Thread_scratch
  | Workgroup_x_extent
  | Workgroup_y_extent
  | Workgroup_z_extent
  | Grid_x_extent
  | Grid_y_extent
  | Grid_z_extent
  | Device_memory
[@@deriving sexp_of, compare, equal]

type severity =
  | Expected
  | Compiler_bug
  | Configuration
      (** The toolchain configuration rejects any code, not this code (gh-ocannl-1350): an explicit
          compiler setting the compiler does not accept, a compiler command that names no compiler,
          a broken local toolchain. A user error, so {!exception_of_cause} renders it as
          [Utils.User_error]. *)
  | Environment
      (** The host refused an artifact the compiler built, for a reason that is neither the code nor
          the configuration (gh-ocannl-1717): a code-signing or system-policy refusal at load, a
          library that is missing after a successful compile. Typically transient -- a policy daemon
          or a filesystem under load -- so rerunning usually succeeds. {!exception_of_cause} renders
          it as [Failure]: the operation failed, but the caller misused nothing (which
          [Invalid_argument] would claim) and has nothing to fix (which [Utils.User_error] would).
      *)
[@@deriving sexp_of, compare, equal]

type execution_effect = No_device_writes | Writes_may_have_occurred
[@@deriving sexp_of, compare, equal]

type cause =
  | Illegal_schedule of { check : string; detail : string }
  | Unsupported of { feature : string; detail : string }
  | Resource_exceeded of {
      resource : resource;
      requested : int;
      limit : int option;
      detail : string;
    }
  | Backend_rejected of { backend : string; stage : string; severity : severity; detail : string }
  | Unclassified of { phase : phase; exn_constructor : string; detail : string }
      (** An exception no classifier recognized, contained as a decline. [exn_constructor] is the
          exception's constructor name (["Invalid_argument"]); [detail] is [Exn.to_string] of the
          whole exception, so it renders the message WRAPPED in its constructor (for example
          [(Invalid_argument "...")], the message sexp-quoted). A test reading the message matches
          [detail] by substring, never by equality with the message. *)
  | Seed_evicted of { family : string; detail : string }
      (** A detected seed site the search declined to propose because a candidate-volume cap bound
          (gh-ocannl-541): the site was reachable and ranked, and lost only to the cap. Recorded in
          the decline census so a previously-proposed site that stops being proposed leaves a signal
          instead of vanishing. [family] names the seed family (e.g. ["split_reduce"]). *)
  | Not_dispatched of { origin : string; detail : string }
      (** A candidate the search refused to run on a GPU backend because it binds no hardware
          dimension (gh-ocannl-532): the whole routine would execute in one work-item. Nothing is
          wrong with the candidate — the backend's execution model is what rejects it — but it is a
          decline like any other, and leaving it out of the census made a GPU search that timed one
          candidate indistinguishable from one whose candidates all failed (gh-ocannl-543). [origin]
          names where the refusal happened: ["baseline"] (the serial baseline), ["candidate"] (a
          compiled candidate that degenerated to a serial form), or ["beam_move"] (a menu move
          pruned before compile because it provably cannot parallelize an already unparallelized
          incumbent). *)
[@@deriving sexp_of, equal]

type rejection_key =
  | Illegal_schedule_key of string
  | Unsupported_key of string
  | Resource_exceeded_key of resource
  | Backend_rejected_key of string * string * severity
  | Unclassified_key of phase * string
  | Seed_evicted_key of string
  | Not_dispatched_key of string
[@@deriving sexp_of, compare, equal]

val key_of_cause : cause -> rejection_key
val detail_of_cause : cause -> string
val exception_of_cause : cause -> exn

val compiler_stage : string
(** The [stage] of a {!Backend_rejected} raised when a backend's compiler rejected the generated
    code: one name across backends, so the blocker census groups "our codegen does not compile".
    Built by [C_syntax.compiler_rejection]. *)

val dlopen_stage : string
(** The [stage] of a {!Backend_rejected} raised when the host's dynamic loader refuses a kernel the
    compiler built. [Compiler_bug] for an undefined symbol or a missing dependency (gh-ocannl-1077);
    {!Environment} for a code-signing or policy refusal, or a library gone by the time it is loaded
    (gh-ocannl-1717). *)

val artifact_missing_stage : string
(** The compiler reported success but its library did not appear before the timeout: an
    {!Environment} rejection (gh-ocannl-1717). *)

val codesign_stage : string
(** The requested host signing step rejected the compiled library: a {!Configuration} rejection,
    since the step runs only when [cc_backend_verify_codesign] asks for it (gh-ocannl-1728). *)

val toolchain_stage : string
(** The stage of a {!Configuration} rejection at [Backend_compile]: the kernel failed to compile,
    and so did a trivial kernel under the same command and flags (gh-ocannl-1350). *)

val uncontainable : phase -> cause -> bool
(** Whether a typed cause must end a search rather than decline one candidate: {!protect} makes it
    {!Fatal} although it is typed, also when its {!Cause_at} arrives inside a cleanup wrapper
    (gh-ocannl-2821). Exactly three post-compile host-boundary stages at [Backend_link] are
    uncontainable: {!artifact_missing_stage} violates the successful compiler's output contract;
    {!codesign_stage} rejects a host/toolchain prerequisite; {!dlopen_stage} refuses a library the
    compiler built. The first two provide no evidence against a candidate's schedule
    (gh-ocannl-1142). The third can correlate with candidates: gh-ocannl-1045's missing [-lm] broke
    only kernels referencing libmvec, so absorbing it quietly favored slower candidates avoiding
    those symbols (gh-ocannl-1077). A JIT rejecting one candidate's PTX remains a counted decline.
    So is a compiler rejecting one candidate's source, except at {!toolchain_stage}: a toolchain
    that compiles nothing would reject every candidate alike (gh-ocannl-1350). *)

type fatal = {
  exn : exn;
  backtrace : Stdlib.Printexc.raw_backtrace;
  phase : phase;
  candidate : string option;
  cause : cause option;
      (** The typed cause of a fatal failure that has one: an {!uncontainable} cause, or one
          escalated by {!fatal_of_classified}. [None] for an exception nothing classified. *)
}

type classified_cause = { phase : phase; cause : cause; execution_effect : execution_effect }
[@@deriving sexp_of, equal]
(** [phase] is where the failure was raised, not where the enclosing {!protect} was installed: a
    narrow tag or a preserved cause reports its own phase, and a backend classifier's answer is
    pinned to the phase it was handed. This is what lets a report say whether a candidate died at
    link, at launch, or at sync. *)

type failure = Classified of classified_cause | Fatal of fatal
type 'a outcome = ('a, failure) Result.t

val fatal_of_classified : ?candidate:string -> classified_cause -> fatal
(** Escalates a classified rejection that cannot be contained after all — a launch failure whose
    execution effect is [Writes_may_have_occurred], with no API to restore the damaged lineage. The
    cause is rendered into its public exception; the backtrace is the escalation site, since the
    original raise was already contained. *)

type exn +=
  private
  | Cause_at of phase * cause
        (** A typed cause on its way to a {!protect}, with the phase it was raised at. Every module
            can match it; only the functions below build it, one per phase that raises typed causes.
        *)

val transform_decline : cause -> exn
(** {!Cause_at} at [Transform]. *)

val limits_decline : cause -> exn
(** {!Cause_at} at [Hardware_limits]. *)

val compile_decline : cause -> exn
(** {!Cause_at} at [Backend_compile]. *)

val link_decline : cause -> exn
(** {!Cause_at} at [Backend_link]. *)

val codegen_decline : cause -> exn
[@@alert
  codegen_decline
    "A kernel is declined at Backend_codegen by the finished-kernel judgment alone: add a \
     constructor to Schedule.legality_violation and a check that finds it, and raise it through \
     Schedule.or_decline_kernel."]
(** {!Cause_at} at [Backend_codegen] (ahrefs/ocannl#2665). [Schedule.or_decline_kernel] is its one
    caller in the libraries: a renderer that finds a schedule it cannot render has found a check the
    judgment is missing. This repository's root [dune] file makes the alert an error. *)

exception Raised_at of phase * exn * Stdlib.Printexc.raw_backtrace

exception Link_floor_violation of string
(** A complete candidate contradicts its base lowering's allocation floor. Fatal for every
    provenance. *)

exception
  Device_memory_exhausted of {
    backend : string;
    requested : int;  (** Bytes of the one allocation the device refused. *)
    free : int option;  (** The driver's free bytes, read after the refusal. *)
    detail : string;  (** The driver's own report. *)
  }
(** The device refused a buffer allocation (gh-ocannl-1326). Raised by a GPU backend's pool
    allocator in place of its driver's out-of-memory error, so that every allocation site — a
    compile's delta, a transfer's destination — reports it in one backend-independent shape.
    {!protect} classifies it as a contained {!Resource_exceeded} [Device_memory] decline with
    [No_device_writes], whatever the backend's own classifier says (an allocation precedes any
    dispatch) -- when it arrives bare. Inside [Base.Exn.Finally] it explains one of two failures;
    [Stdlib.Fun.Finally_raised] exposes only the cleanup's exception, so whether the body also
    failed is unknown. Either wrapper is classified as any other exception (gh-ocannl-2821);
    {!Autotune_core.Make.tune} refuses a whole search when its baseline compile, one candidate's
    footprint, meets it. *)

val wait_bound_stage : string
(** The stage of a {!Wait_bound_expired} rejection (gh-ocannl-2134). *)

exception
  Wait_bound_expired of {
    backend : string;
    bound_s : float;  (** The bound the wait was given, in seconds. *)
    depth : int;  (** How many launches the wait closed. *)
    reference_ms : float option;
        (** The per-launch reading the bound multiplied, [None] where only the floor applied. *)
  }
(** A tuner timing window's wait outlived its host-side bound (gh-ocannl-2134): the device's work is
    still outstanding, with no status from the driver to classify (a GPU kernel that never ends,
    which macOS 27.2 does not kill). {!protect} classifies it itself, before the backend's
    classifier, as an [Expected] {!Backend_rejected} decline at {!wait_bound_stage} with
    [Writes_may_have_occurred]: the abandoned work may still be writing the lineage's buffers, so a
    search counts the decline once and then ends. Like {!Device_memory_exhausted}, only when it
    arrives bare (gh-ocannl-2821). Not a GPU hang: elapsed time proves only that the wait exceeded
    its policy. *)

type provenance = Candidate | Cache_replay | Advisory | User_schedule
[@@deriving sexp_of, compare, equal]

val is_process_fatal : exn -> bool
(** Interrupt, host OOM, assertion, stack overflow, link-floor invariant or
    {!Affine.Crosscheck_divergence}: failures best-effort reporting must preserve. Also seen through
    the cleanup wrappers (gh-ocannl-2760): [Base.Exn.Finally (e, e')] is fatal when either half is,
    [Stdlib.Fun.Finally_raised e] when [e] is; and through the {!tag} transport (gh-ocannl-2821):
    [Raised_at (_, e, _)] when [e] is. *)

val must_propagate : exn -> bool
(** {!is_process_fatal}, plus {!Utils.Invalid_config_value} and {!Utils.Settings_changed}. Cleanup
    and placement-arm containment preserve configuration and settings-generation failures too:
    unlike a reporting callback's failure, an invalid setting or mid-operation regime change belongs
    to the whole call, not to the schedule or arm that happened to observe it first. Seen through
    the same cleanup wrappers and transport as {!is_process_fatal}. *)

val protect :
  ?strict:bool ->
  classify_backend:(phase -> exn -> classified_cause option) ->
  provenance:provenance ->
  phase:phase ->
  ?candidate:string ->
  (unit -> 'a) ->
  'a outcome
(** Runs a phase boundary while preserving typed causes and raw backtraces. [strict] is exposed for
    policy tests; production callers should omit it and use [strict_failure_classification]. *)

val protect_result :
  ?strict:bool ->
  classify_backend:(phase -> exn -> classified_cause option) ->
  provenance:provenance ->
  phase:phase ->
  ?candidate:string ->
  (unit -> ('a, cause) Result.t) ->
  'a outcome
(** {!protect} for a body that returns its refusals (gh-ocannl-3027): [Error cause] is the failure
    that raising [Cause_at (phase, cause)] in the body would have been, with the boundary's own
    [phase]. What the body raises is judged as by {!protect}. *)

val tag : phase -> (unit -> 'a) -> 'a
(** Tags an exception with the narrow phase where it was raised, preserving its raw backtrace.
    Existing typed transport exceptions pass through unchanged. *)

val raise_cause : cause -> _
(** Renders a typed internal cause using the exception contract of the existing public APIs. *)

val raise_failure : failure -> _
(** Re-raises a fatal failure with its original backtrace, or renders a classified cause. *)
