(** {1 Training recipes}

    The user-facing training layer over the context API ({!Context}): building the forward, backprop
    and optimizer computations of a loss, compiling and running them, the training-loop utilities
    (learning-rate schedules, gradient clipping, outlier detection), placement autotuning, and
    printing tensors from a context. *)

open Ocannl_tensor

(** {2 Shorthands} *)

(** Virtualization settings and debug toggles, for configuring a session from code. *)
module CDSL : sig
  val virtualize_settings : unit -> Ir.Low_level.virtualize_settings
  (** The process-wide virtualization settings, resolved on first call
      ({!Ir.Low_level.virtualize_settings}). *)

  val enable_all_debugs : ?debug_logs:bool -> unit -> unit
  (** Raises the log level to at least 2 and turns on the build-directory debug files; with
      [debug_logs] (default [false]) also turns on logging from routines. *)

  val disable_all_debugs : unit -> unit
  (** Undoes {!enable_all_debugs}: turns off logging from routines and the build-directory debug
      files, and sets the log level to 0. *)
end

(** Index-binding shorthands over {!Ir.Indexing}. *)
module IDX : sig
  val empty : 'a Ir.Indexing.bindings
  (** No static indices. *)

  val get_static_symbol :
    ?static_range:int ->
    (int -> 'a) Ir.Indexing.bindings ->
    Ir.Indexing.static_symbol * 'a Ir.Indexing.bindings

  val find_exn : Ir.Indexing.lowered_bindings -> Ir.Indexing.static_symbol -> int ref
end

val run : Context.t -> Context.routine -> unit
(** Runs [routine] in [ctx], discarding the resulting context. *)

(** {2 Placement requests}

    [Materialize] requests device storage. This rounds the value to storage precision on backends
    with wider compute or accumulator precision. Add [Observe] to read the stored value through its
    context (see [docs/precision_inference.md#storage-compute-and-placement]). *)

val materialize_non_literals :
  ?comp:Ir.Assignments.comp -> Tensor.t -> (Ir.Tnode.t * Ir.Tnode.request) list
(** Returns [(tn, Ir.Tnode.Materialize)] for every embedded node of [t] with unspecified mode that
    is not a constant literal and not marked [Require_virtual] in [comp]. *)

(** {2 Forward, backprop and the optimizer} *)

val forward : Tensor.t -> Ir.Assignments.comp
(** Sets the tensor's value as materialized (device-resident, inspectable on demand via the
    context), and returns the tensor's forward code with a label-derived comment. *)

val loss_accumulator : ?label:string -> unit -> Tensor.t
(** A scalar non-differentiable accumulator for {!grad_update}'s [?accum_loss]: zero-initialized at
    allocation and materialized. Read it with [Context.get_values] (which awaits the device) and
    reset it with [Context.set_values ctx t.value [| 0. |]] — e.g. once per epoch. *)

val trainable_params : Tensor.t -> (Tensor.t, Tensor.comparator_witness) Base.Set.t
(** The subset of [loss.params] that [loss]'s backprop actually trains: the parameters whose
    gradient the backprop code writes ([Asgns.collect_written]). [t.params] deliberately answers a
    broader question — which parameter leaves the forward graph reads, hence what {!init_params}
    must initialize and {!Persistence} must save — so a parameter detached behind
    {!Operation.stop_gradient} (a frozen backbone) stays in [loss.params] while its gradient is
    neither zeroed nor written. Stepping it anyway would apply weight decay to weights the user
    froze (gh-ocannl-673); the optimizer-side helpers ({!sgd_update}, {!grad_l2_norm},
    {!clip_by_global_norm}, {!grad_checksum}) therefore derive this set instead of trusting
    [loss.params]. Empty when [loss] is not differentiable.

    It is the optimizer's {e default}: the weights it steps. A differentiable leaf that is not a
    parameter ([Operation.init ~mutable_:true ~grad_spec:Require_grad] -- an optimized input, an
    adversarial perturbation) is left out by design: it is stepped apart from the weights, and its
    gradient must not rescale ({!clip_by_global_norm}) or gate ({!grad_checksum}) the weight step.
    Select it through each helper's [?params]. Gradient {e life cycle} -- what
    {!grad_update}[ ~accum_steps] accumulates and {!zero_params_grads} resets -- is not keyed on
    this set but on every leaf gradient the backprop writes, parameters and [Require_grad] leaves
    alike (gh-ocannl-1743). *)

val grad_update :
  ?setup_for_parallel:bool ->
  ?accum_steps:int ->
  ?accum_loss:Tensor.t ->
  ?loss_scale:Tensor.t ->
  Tensor.t ->
  Ir.Assignments.comp
(** Returns the tensor's forward, zeroing gradients, and backprop code wrapped with label-derived
    comments. Sets the tensor's value as materialized. If [setup_for_parallel] is true (false by
    default), sets the trained parameters' gradients as "non-local" (on-device). When [accum_loss]
    is given (see {!loss_accumulator}), the update also accumulates the loss value into it
    ([accum_loss =+ loss]): training loops can then read the loss sum once per epoch instead of once
    per step — on GPU backends a per-step [Context.get_values] awaits the whole device, serializing
    the stream, while steps that only accumulate on device queue up and overlap with host-side
    scheduling. When [loss_scale] is given (see {!Mixed_prec.Loss_scaler}), the backprop is seeded
    with the scale's value instead of 1 ([loss.grad =: loss_scale]), so all gradients come out
    multiplied by the scale — unscale them before the optimizer update (the [grad_unscale] argument
    of {!sgd_update}).

    When [accum_steps] is given (gh-ocannl-465), the returned code is a {e micro-step} of gradient
    accumulation, llm.c-style: leaf gradients — of parameters and of [~grad_spec:Require_grad]
    leaves alike, every one the backprop writes (gh-ocannl-1743) — are NOT zeroed here (they are
    materialized so they persist across runs, and each micro-step's backprop [=+]-accumulates into
    them — run {!zero_params_grads} at the start of each accumulation cycle instead), while
    intermediate gradients are still zeroed every micro-step; and the backprop seed is pre-scaled by
    [1/accum_steps] (folded with [loss_scale] if both are given), so after [accum_steps] runs the
    leaf gradients hold the mean of the micro-batch gradients — matching a single batch
    [accum_steps] times larger under a mean-reduced loss. Run the optimizer step once per cycle,
    after the last micro-step. The code states the cycle
    ({!Ir.Assignments.field-accumulation_runs}): [Context.run] refuses the routine's
    [accum_steps + 1]-th run since the gradients' last reset (gh-ocannl-1781) -- without the
    argument, its second -- so a forgotten {!zero_params_grads} is refused rather than summing every
    step's gradient.

    Two objectives sharing a tensor (content and style losses over one [Require_grad] image, two
    losses over one parameter) each carry only their own contribution to its gradient, and only the
    first-constructed one carries its zeroing, so [Context.compile] refuses two plain [grad_update]s
    over it in one lineage (gh-ocannl-1744). Compute them in one routine, as [grad_update] of a loss
    over their sum; or, for a shared leaf, compile {!zero_params_grads} [~params] first and then a
    [grad_update ~accum_steps:1] per objective: with [accum_steps], neither zeroes the leaf, and
    after the reset and both runs its gradient is the sum's. *)

val zero_params_grads :
  ?params:(Tensor.t, Tensor.comparator_witness) Base.Set.t -> Tensor.t -> Ir.Assignments.comp
(** Code zeroing the leaf gradients [loss]'s backprop writes, or [?params]'s, as a standalone
    computation: the gradient-accumulation counterpart of {!grad_update}[ ~accum_steps] (which
    deliberately does not zero them), so its default is exactly the set accumulation keeps — the
    trained parameters' gradients {e and} those of [~grad_spec:Require_grad] leaves (gh-ocannl-1743;
    before, only the parameters', and an accumulated input gradient grew across cycles). Compile it
    as its own routine and run it at the start of each accumulation cycle — before the first
    micro-step, llm.c-style ("we're about to += accumulate into them"). *)

val grad_checksum :
  ?params:(Tensor.t, Tensor.comparator_witness) Base.Set.t ->
  Tensor.t ->
  Tensor.t * Ir.Assignments.comp
(** A scalar checksum over the trained parameters' gradients ({!trainable_params}, or [?params]) of
    [loss]: returns the flag tensor and the code that resets it to 0 and accumulates the sum of
    every gradient cell into it. The sum is non-finite if and only if some gradient cell is
    non-finite (a finite sum cannot arise from non-finite cells: same-sign infinities stay infinite,
    opposite-sign infinities and NaNs produce NaN; a spurious overflow of large finite gradients
    only triggers a benign extra backoff). Sequence it after {!grad_update} in the same routine,
    read the flag with [Context.get_values] and gate the optimizer step on [Float.is_finite] — the
    dynamic loss scaling recipe ({!Mixed_prec.scaled_step}) does exactly this. *)

val sgd_one :
  learning_rate:Tensor.t ->
  ?momentum:float ->
  ?weight_decay:float ->
  ?nesterov:bool ->
  ?grad_unscale:Tensor.t ->
  ?grad_scale:Tensor.t ->
  ?update_gate:Tensor.t ->
  Tensor.t ->
  Ir.Assignments.comp
(** See: https://github.com/tinygrad/tinygrad/blob/master/tinygrad/nn/optim.py

    When [grad_unscale] is given (the reciprocal of {!grad_update}'s [loss_scale]), the gradient is
    first multiplied in place by it, so the optimizer math below — including the momentum buffer —
    sees unscaled gradients, and so does any later reader of [p.grad] (e.g. gradient clipping).

    When [grad_scale] is given (a broadcastable scalar, e.g. {!field-grad_clipping.grad_scale} of
    {!clip_by_global_norm}, gh-ocannl-465), the gradient is multiplied by it {e as read} into the
    update — the gradient buffer itself is left untouched (llm.c folds its clipping scale into the
    optimizer kernel the same way): later readers, the next accumulation cycle, and logged gradient
    norms all see the unclipped values, and no extra per-parameter sweep is emitted. The scale
    applies to the gradient only, before weight decay's [p] term joins the delta.

    When [update_gate] is given (a broadcastable scalar holding 1 to apply the step and 0 to skip
    it, computed on device — see [Mixed_prec.gated_scaled_update], gh-ocannl-492 task 5), every
    optimizer-state mutation is gated by [Where] {e selection}: on a skipped step the parameter and
    the momentum buffer keep their previous values exactly. Selection, not multiplication — the
    skipped steps are the ones whose gradients hold [inf]/[nan], and [0 * inf] is [nan].

    The step on [p] is marked as meant to last ({!Ir.Assignments.field-persists}, gh-ocannl-2027):
    [Context.compile] refuses a routine that both steps [p] and recomputes it without reading it --
    a computed node, or a view of one -- since each of its runs undoes the last step, and
    [Context.run] refuses a run of a separate routine whose forward code recomputes [p] while [p]'s
    buffer holds a step, since that run would silently undo it. A forward run once before the steps
    stays legal, and so does one building on the value (a running statistic). A hand-written [%cd]
    step states the same with {!Ir.Assignments.persisting}. *)

val sgd_update :
  learning_rate:Tensor.t ->
  ?momentum:float ->
  ?weight_decay:float ->
  ?nesterov:bool ->
  ?grad_unscale:Tensor.t ->
  ?grad_scale:Tensor.t ->
  ?update_gate:Tensor.t ->
  ?params:(Tensor.t, Tensor.comparator_witness) Base.Set.t ->
  Tensor.t ->
  Ir.Assignments.comp
(** Maps {!sgd_one} over the parameters [loss] trains ({!trainable_params}, or [?params]): a
    parameter frozen behind {!Operation.stop_gradient} takes no step — in particular no weight decay
    (gh-ocannl-673). A [~grad_spec:Require_grad] leaf (input optimization) takes a step only when
    passed in [?params]; raises when the default set is empty, as for a loss with no parameters.
    Such a leaf must be writable data ([Operation.init ~mutable_:true ~grad_spec:Require_grad]): a
    stepped tensor whose value [loss]'s forward code re-establishes with a fetch on every run -- a
    [Tensor.term_init] or literal with at most [limit_constant_fill_size] values -- raises
    [Session_error] naming it, since the next forward pass would undo each step (gh-ocannl-1776).
    {!sgd_one} sees no loss, so stepping such a tensor directly is refused later, by
    [Context.compile] (gh-ocannl-1876).

    A stepped tensor that [loss]'s forward code recomputes without reading it, a computed node or a
    view of one (gh-ocannl-1998), is refused as for {!sgd_one}: by [Context.compile] in a routine
    carrying both the forward and the step, or by [Context.run] at the run of a separate forward
    after a step (gh-ocannl-2027). One computed by a forward run once, before the steps, keeps them.
*)

val sequential_loop : f:(unit -> unit) -> (Ir.Indexing.static_symbol * int ref) list -> unit
(** All and only bindings with associated ranges are iterated, with the binding's initial value
    lost. Bindings without ranges remain at their initial values, as do symbolic extents (gh-490):
    an extent is a size set once by the user, not an index to iterate.

    [f] need not wait for the device: {!Context.run} reads the bindings at the dispatch, so the next
    iteration may rebind them immediately whatever the backend schedules asynchronously. *)

(** {2 Training-loop utilities (gh-ocannl-465)}

    Host-side learning-rate schedules, global-norm gradient clipping, and a loss/grad-norm outlier
    detector — ports of llm.c's loop scaffolding ([llmc/schedulers.h], [llmc/global_norm.cuh],
    [llmc/outlier_detector.h]); the gradient-accumulation piece is {!grad_update}[ ~accum_steps] +
    {!zero_params_grads} above. *)

(** Host-side learning-rate schedules: pure functions from the step number to a float, fed to the
    device via {!scheduled_learning_rate} (or any host-written scalar). All schedules start with a
    linear warmup over [warmup_steps] steps ([base_lr * (step+1) / warmup_steps]; no warmup when 0)
    and decay toward [base_lr *. final_frac] at [total_steps]. Steps beyond [total_steps] clamp to
    the final value. *)
module Lr_schedule : sig
  type kind =
    | Constant  (** [base_lr] after warmup; [final_frac] is ignored. *)
    | Cosine  (** Half-cosine from [base_lr] down to [base_lr *. final_frac]. *)
    | Linear  (** Straight line from [base_lr] down to [base_lr *. final_frac]. *)
    | Wsd of { decay_frac : float }
        (** Warmup-stable-decay (arXiv:2405.18392): hold [base_lr] until the final [decay_frac]
            fraction of [total_steps] (llm.c uses 0.2), then decay as [1 - sqrt(ratio)]. *)

  type t = {
    kind : kind;
    base_lr : float;
    warmup_steps : int;
    total_steps : int;
    final_frac : float;  (** The final learning rate as a fraction of [base_lr]. *)
  }

  val learning_rate : t -> step:int -> float
  (** The learning rate at [step] (0-based). *)
end

val host_scalar : l:string -> float -> Tensor.t
(** A device-resident, broadcastable scalar the host can overwrite with [Context.set_values].
    Data-backed on purpose: a 1-element [term_init] would come out as a [Constant] fetch, re-fetched
    by every step's forward code, so [Context.set_values] would refuse it (gh-ocannl-1959). The
    [bcast_if_1] axis basis (as in [Tensor.number]) lets the scalar broadcast into tensors of any
    shape. *)

val scheduled_learning_rate :
  ?label:string -> Lr_schedule.t -> Tensor.t * (Context.t -> step:int -> Context.t)
(** A learning-rate scalar driven by a host-side schedule: returns the tensor (pass it as
    {!sgd_update}'s [~learning_rate]) and a setter overwriting it with the schedule's value at
    [step] — call the setter once per step, before running the optimizer routine. The overwrite is a
    tiny host-to-device transfer, not a recompilation. *)

val grad_l2_norm :
  ?grad_unscale:Tensor.t ->
  ?label:string ->
  ?params:(Tensor.t, Tensor.comparator_witness) Base.Set.t ->
  Tensor.t ->
  Tensor.t * Ir.Assignments.comp
(** A scalar holding the global L2 norm over the gradients of the parameters [loss] trains
    ({!trainable_params}, or [?params]): returns the norm tensor (materialized and observable — read
    it with [Context.get_values] for logging or {!Outlier_detector} feeding) and the code that
    computes it: per-parameter sum-of-squares einsum reductions (deterministic by construction —
    OCANNL emits no atomics) followed by a square root. Sequence it after {!grad_update} in the same
    routine or a later one. Like {!grad_checksum}, it must be called only after the model and the
    loss are fully constructed.

    When [grad_unscale] is given (the reciprocal of a {!Mixed_prec.Loss_scaler}'s scale), the norm
    is multiplied by it after the square root, so the result is the true-magnitude norm even when
    backprop was seeded with a loss scale (the buffers themselves still hold scaled gradients at
    this point — {!sgd_one} unscales them in place later). *)

type grad_clipping = {
  grad_norm : Tensor.t;
      (** The pre-clip global L2 norm (observable — read it for logging or outlier detection). *)
  grad_scale : Tensor.t;
      (** The clipping scale, computed on device: [min(1, max_norm / grad_norm)]. Pass it as
          {!sgd_update}'s [~grad_scale] so it folds into the update. *)
  clip_comp : Ir.Assignments.comp;
      (** Sequence it after the gradient update and before the optimizer step (all three can be one
          routine — no host round-trip is involved). *)
}
(** What {!clip_by_global_norm} returns. *)

val clip_by_global_norm :
  ?grad_unscale:Tensor.t ->
  ?label:string ->
  ?params:(Tensor.t, Tensor.comparator_witness) Base.Set.t ->
  max_norm:float ->
  Tensor.t ->
  grad_clipping
(** Global-norm gradient clipping, llm.c-style ([llmc/global_norm.cuh] feeding [grad_scale] into the
    AdamW launch): the returned scale leaves gradient buffers untouched and multiplies the gradients
    as the optimizer reads them ({!sgd_update}[ ~grad_scale]).

    Behavior at the edges of the finite range, deliberately (matching llm.c's
    [grad_scale = grad_clip / grad_norm], which shares both properties): a [nan] norm fails the
    ordered comparison and selects scale 1 — clipping does not gate non-finite gradients, combine
    with {!grad_checksum} or [Mixed_prec.gated_scaled_update] for inf/nan defense. An {e infinite}
    norm — including the overflow of squaring a finite f32 gradient component above ~1.8e19 (the
    accumulator is f32 and narrow-storage gradients widen at load, so storage precision does not
    lower that threshold) — makes the ratio 0, suppressing the gradient term entirely: the step
    degrades to weight decay alone, strictly more conservative than rescaling an explosion of that
    magnitude to [max_norm], and self-recovering since the buffers are untouched. *)

(** A sliding-window z-score outlier detector for host-observed scalars (per llm.c's
    [llmc/outlier_detector.h]): feed it the per-step loss and/or {!grad_l2_norm} values and skip the
    optimizer step when the returned z-score exceeds a threshold. Pure host-side state; use one
    detector per monitored quantity. *)
module Outlier_detector : sig
  type t
  (** The sliding window and its fill state. *)

  val create : ?window_size:int -> unit -> t
  (** A detector over a window of [window_size] samples (default 128, must be positive). *)

  val update : t -> float -> float
  (** Returns [v]'s z-score against the sliding window of the {e previously} recorded values, then
      records [v] (replacing the oldest sample): [Float.nan] until the window has filled — treat
      that as "not an outlier". Three deliberate departures from llm.c's [update_detector]: the
      score is computed {e before} [v] joins the window, since self-inclusion dilutes the baseline
      and caps any finite spike's score at [sqrt (n - 1)] — for a small window that bound sits below
      reasonable thresholds; a non-finite [v] never enters the window and scores [infinity], so any
      finite threshold flags it and the update is skipped, while later samples still get a healthy
      baseline; and the moments are recomputed from the stored window on normalized values instead
      of llm.c's running [sum]/[sum_sq] — the [E[x^2] - E[x]^2] form cancels catastrophically for a
      window with a large common offset and small variance, and even a centered sum can overflow
      once samples near the float maximum have been recorded, turning later scores into 0 or [nan] —
      false passes. Normalization goes first so every intermediate is bounded:
      [mag = max_i (abs x_i)] is a pure maximum (cannot overflow), the mean is accumulated as
      [x /. mag /. n] (partial sums within [[-1, 1]]), and deviations [x/mag - mean/mag] lie in
      [[-2, 2]] — no finite window can overflow any of it; O(window) per step is free on the host
      where llm.c needed O(1) in a kernel-adjacent loop. A genuinely constant-valued window has
      standard deviation 0, making the z-score of any deviation [infinity] (and of [v = mean], 0).
  *)

  val save_state : t -> string
  (** The detector's state -- its window size, fill count, replacement position and every sample,
      floats in exact hexadecimal -- as one line, for a resumable checkpoint to carry in
      [Checkpoint.progress]'s [extra] under a key of the loop's choosing (gh-ocannl-1726). A
      detector restarted empty at a resume scores [nan] until its window refills, so the steps it
      would have skipped run: the resumed run is another run. *)

  val restore_state : t -> string -> unit
  (** [restore_state t s] puts the state {!save_state} encoded in [s] back into [t], a detector
      created afresh by the resumed program; its next {!update} scores as the saved detector's would
      have, bit for bit. Raises [Failure] when [s] is not such an encoding, or was saved from a
      detector over a different [window_size] (naming both sizes): the window cannot be resized
      without changing the scores. *)
end

(** {2 Compiling and running} *)

val memory_budget_setting : unit -> Memory_budget.t option
(** gh-ocannl-498 rematerialization: the configured device-memory budget for a compiled routine, or
    [None] when there is none (the default — under which the planning pass never runs and
    compilation is bit-for-bit what it was). The setting is a byte count with an optional K/M/G
    suffix (powers of 1024), the word [minimize], or 0 / off / false / none. *)

val to_routine :
  Context.t ->
  ?output_cd_file:bool ->
  ?requests:(Ir.Tnode.t * Ir.Tnode.request) list ->
  ?budget:Memory_budget.t ->
  ?max_candidates:int ->
  ?budget_report:(Memory_budget.plan -> unit) ->
  Ir.Indexing.unit_bindings ->
  Ir.Assignments.comp ->
  Context.t * Context.routine
(** Compiles [comp] and returns the post-compile context together with the routine. [budget],
    [max_candidates] and [budget_report] are the gh-ocannl-498 rematerialization seam: [comp]'s
    inlining decision vector is planned by {!Memory_budget.fit} against [budget], or else against
    config [memory_budget] ({!memory_budget_setting}). With neither, nothing is planned and the
    compile is exactly what it was; [budget_report], if given, observes the plan that shipped.

    The post-compile context is returned rather than discarded (gh-ocannl-772), matching
    {!Context.compile} and {!run_once}: chain it into the next compile instead of reaching into
    [routine.context] for the same value. A caller that only wants the routine can [snd] this. Under
    a budget, the plan's decision context is an ancestor the caller never holds; the returned
    context's release unit adopts it ({!Context.adopt_ancestor}, gh-ocannl-1762), so the
    {!Context.release} of that context, or of [routine.context], releases it too.

    The routine is named by [comp]'s code ({!Ir.Assignments.get_name_exn}); this takes no [?name],
    so a nameless [comp] -- a bare [t.forward] rather than {!forward}[ t] -- is refused with a
    [Utils.User_error] before anything else, naming the fixes that apply here. *)

val ranged_launch_param : Ir.Indexing.static_symbol -> string option
(** The kind of a launch parameter that has a range, so that 0 is not a neutral value for it, and
    [None] for an unranged one: a batch-slice role, which shape inference claims as soon as the
    slicing tensor is built (its range may be inferred), or a declared [static_range] (a symbolic
    extent, a ranged static index). The [ranged] argument of [Ir.Indexing.resolve_launch_values]
    (gh-ocannl-1629). *)

val init_params :
  ?reinit_all:bool -> Context.t -> Ir.Indexing.unit_bindings -> Tensor.t -> Context.t
(** [init_params] initializes the parameters of [t], via running their forward code or copying from
    the host as appropriate. If [reinit_all] is true, all parameters are reinitialized, otherwise
    only the parameters [ctx] has not initialized yet ({!Context.is_initialized}) are initialized.
    The initialization routine runs once, with every launch parameter of the bindings at 0. *)

val run_once :
  ?output_cd_file:bool ->
  ?skip_init:bool ->
  ?reinit_all:bool ->
  ?bindings:Ir.Indexing.unit_bindings ->
  ?launch_values:(Ir.Indexing.static_symbol * int) list ->
  ?requests:(Ir.Tnode.t * Ir.Tnode.request) list ->
  ?budget:Memory_budget.t ->
  ?max_candidates:int ->
  ?budget_report:(Memory_budget.plan -> unit) ->
  f:(Tensor.t -> Ir.Assignments.comp) ->
  Context.t ->
  Tensor.t ->
  Context.t
(** [run_once] is a wrapper around {!init_params} that additionally runs code of [f t] and returns
    the context. If [skip_init] is true (false by default), no initialization is performmed. If
    [reinit_all] is true (false by default), all parameters are reinitialized, otherwise only the
    parameters [ctx] has not initialized yet are initialized. The routine of [f t] runs once, with
    each launch parameter of [bindings] at the value [launch_values] gives it; an unranged one it
    leaves out runs at 0, and a RANGED one it leaves out (a batch-slice index, a ranged static
    index, a symbolic extent) is refused, naming it, before anything is initialized or compiled: 0
    would silently run only the first slice (gh-ocannl-1629, the gh-ocannl-940 contract). To run
    every value of a range, compile with {!to_routine} and iterate with {!sequential_loop}. A value
    for a symbol [bindings] does not bind, or given twice, is refused too.

    If [output_cd_file] is true, the global setting [output_debug_files_in_build_directory] must be
    true, and the update code is output to a file before shape inference potentially crashes at
    [init_params]. As with {!to_routine}, the routine is named by the code of [f t]: a nameless one
    is refused, before anything is initialized or compiled.

    [once] is literal: this compiles [f t] and runs it one time. The tensor stays usable -- a loss
    built on it after a {!forward_once} trains through it -- and reuse is a property of the
    compilation lineage, not of the tensor (gh-ocannl-1724): the returned context's lineage holds
    the code fragments [f t] carries, so compiling them again from it ({!run_once} of the same
    tensor, or {!forward}/{!grad_update} of it through {!to_routine}) is refused by
    {!Context.compile}. To run a computation repeatedly, compile it with {!to_routine} and run the
    routine with {!Context.run}; to compile an alternative version, start from a context that does
    not descend from this one (a sibling).

    The session does not pin the tensor either: once its forward code is handed out, it stays a
    backprop root only while the caller holds it, so a graph dropped after a forward-only run is
    reclaimed by the GC (gh-ocannl-1745), which gives back the parameters' gradient zeroing it
    carried (gh-ocannl-1804; see {!Tensor.is_bprop_root}).

    Its buffers come back through {!Context.release} of the returned context: the pools the routine
    of [f t] allocated, and those of the context {!init_params} returned here -- the parameters', an
    ancestor of the result the caller never holds -- which the result adopted
    ({!Context.adopt_ancestor}, gh-ocannl-1762), as it does a memory budget's decision context. So
    release the result as a leaf: after every context compiled from it. The caller's own [ctx] is
    not released with it. *)

val forward_once :
  ?output_cd_file:bool ->
  ?skip_init:bool ->
  ?reinit_all:bool ->
  ?bindings:Ir.Indexing.unit_bindings ->
  ?launch_values:(Ir.Indexing.static_symbol * int) list ->
  ?requests:(Ir.Tnode.t * Ir.Tnode.request) list ->
  ?budget:Memory_budget.t ->
  ?max_candidates:int ->
  ?budget_report:(Memory_budget.plan -> unit) ->
  Context.t ->
  Tensor.t ->
  Context.t
(** [forward_once] is a wrapper around {!run_once} that runs the forward code of [t]. *)

val update_once :
  ?output_cd_file:bool ->
  ?skip_init:bool ->
  ?reinit_all:bool ->
  ?bindings:Ir.Indexing.unit_bindings ->
  ?launch_values:(Ir.Indexing.static_symbol * int) list ->
  ?requests:(Ir.Tnode.t * Ir.Tnode.request) list ->
  ?budget:Memory_budget.t ->
  ?max_candidates:int ->
  ?budget_report:(Memory_budget.plan -> unit) ->
  Context.t ->
  Tensor.t ->
  Context.t
(** [update_once] is a wrapper around {!run_once} that runs the gradient update code of [t]: both
    forward and backprop. *)

(** {2 Placement autotuning}

    Implemented and documented by topic in {!Placement_tuning}. *)

(** Which result {!tune_placements} tries to ship first: the one ranked first by its timings, or,
    for a measurement only, a chosen arm. *)
type placement_arm = Placement_tuning.placement_arm = Measured_winner | Force_arm_a | Force_arm_b

val placement_arm_of_string : source:string -> string -> placement_arm
(** Parses the [tune_ship_arm] spelling of a {!placement_arm}. [source] names what is being parsed,
    for the error message. *)

type shipped = Placement_tuning.shipped = {
  ship_arm : string;
  ship_replayed : bool;
  ship_routine : string;
  ship_report : Autotune.report option;
  ship_compiles : int;
  ship_substituted : bool;
}
(** What {!tune_placements} shipped, as its [on_ship] callback receives it. *)

val tune_placements :
  ?name:string ->
  ?beam_width:int ->
  ?rounds:int ->
  ?repeats:int ->
  ?cache_dir:string ->
  ?timing_ctx:Context.t ->
  ?report:(Autotune.report -> unit) ->
  ?flip_report:(Autotune.report -> unit) ->
  ?inline_flips:int ->
  ?ship_arm:placement_arm ->
  ?placement_store:bool ->
  ?call_budget:float ->
  ?log:bool ->
  ?progress:bool ->
  ?on_ship:(shipped -> unit) ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Context.t * Context.routine
(** Tunes [comp] ({!Autotune.tune}) under the default placements, again with every embedded node of
    [loss] materialized, then under up to [inline_flips] single-node refinements, ranks the results
    by time, and compiles from [ctx] what it returns. {!Placement_tuning.tune_placements},
    {e What ships}, says which result that is, and describes the arguments. *)

val embedded_nodes : Tensor.t -> Ir.Tnode.t list
(** The embedded nodes of [loss]: what the materialize-all arm materializes. *)

val placement_problem :
  ?name:string ->
  ?timing_ctx:Context.t ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Schedule_cache.canonical
(** The identity of the decision problem {!tune_placements} answers, which its placement-decision
    store keys on. *)

val placement_outcome_digest :
  ?name:string ->
  ?timing_ctx:Context.t ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Schedule_cache.placement_decision ->
  string
(** The placement-decision store's replay guard for a decision, recomputed from scratch. *)

val placement_final_identity :
  ?name:string ->
  ?timing_ctx:Context.t ->
  Context.t ->
  Tensor.t ->
  Ir.Assignments.comp ->
  Ir.Indexing.unit_bindings ->
  Ir.Schedule_cache.placement_decision ->
  saved:Ir.Schedule_cache.saved_schedule ->
  segments:Ir.Schedule_cache.saved_segment list option ->
  Ir.Schedule_cache.final_identity Ir.Schedule_outcome.outcome
(** The final identity of a hand-written schedule under a recorded placement decision. *)

val placement_evidence_clean : Autotune.report -> bool
(** Whether a search {!tune_placements} observed is evidence a recorded decision may rest on. *)

(** {2 Printing} *)

val printf :
  ?here:Lexing.position ->
  ?with_grad:bool ->
  ?with_code:bool ->
  ?with_low_level:bool ->
  ?style:Tensor.array_print_style ->
  Context.t ->
  Tensor.t ->
  unit
(** [printf] is a wrapper around {!Tensor.print} that by default sets [~with_code:false],
    [~with_grad:true], and [~style:`Default]. It takes an explicit context and retrieves values on
    demand (gh-ocannl-333): a virtual node is recomputed by {!Context.to_host} (gh-ocannl-777), and
    a node that cannot be read from [ctx] is shown as a placeholder naming why
    ({!Context.observability_tag}). *)

val printf_tree :
  ?here:Lexing.position ->
  ?with_value:bool ->
  ?with_grad:bool ->
  ?depth:int ->
  Context.t ->
  Tensor.t ->
  unit
(** [printf_tree] is a wrapper around {!Tensor.print_tree} that by default sets [~with_value:true],
    [~with_grad:true], and [~depth:9]. It takes an explicit context and retrieves values on demand,
    like {!printf}; the tree's virtual nodes are recomputed together, by one routine
    ({!Context.to_host_all}, gh-ocannl-1737). *)
