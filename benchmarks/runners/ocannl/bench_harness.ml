(* Shared scaffolding for the OCANNL benchmark runners: fixture metadata access, weight injection
   into block-created params by debug-name tokens, the reduced-precision legs and training-step
   shapes, the measurement protocol (parity losses, warmup, per-step-synced percentiles, queued
   mean), and JSON emission. See benchmarks/README.md for the protocol. *)

open Base
open Ocannl
module St = Safetensors
module Tn = Ir.Tnode
module Asgns = Assignments

let get_meta st k = List.Assoc.find_exn (St.metadata st) ~equal:String.equal k
let meta_int st k = Int.of_string (get_meta st k)

let meta_default st k ~default =
  match List.Assoc.find (St.metadata st) ~equal:String.equal k with Some v -> v | None -> default

(** Whether the fixture describes a training workload ([mode: train], the generator's default) as
    opposed to a forward-only one ([mode: infer]). Every runner dispatches its step shape on this,
    the same way the Python runners do. *)
let is_training st = String.equal (meta_default st "mode" ~default:"train") "train"

(* Keys added after fixtures existed (e.g. stride1/stride2) default rather than fail, so
   pre-existing fixtures keep working. *)
let meta_int_default st k ~default =
  match List.Assoc.find (St.metadata st) ~equal:String.equal k with
  | Some v -> Int.of_string v
  | None -> default

let env_flag name = match Stdlib.Sys.getenv_opt name with Some "1" -> true | _ -> false

(** {1 Reduced-precision legs and training-step shapes (gh-ocannl-492 tasks 4 and 5)}

    These live here rather than in a runner because a flag implemented in {e one} runner is
    indistinguishable, from the report, from a cell nobody ran: [BENCH_STATIC_SCALE] and
    [BENCH_GATE_INTERVAL] existed in [bench_mlp] alone, which silently made the gate-cost experiment
    unavailable for every other workload — including [gpt2_mini], the matmul-dominated one where
    reduced precision matters most (gh-ocannl-551). A runner now opts in by calling {!precision_leg}
    with whether its fixture is a training one, and every leg is either available or refused with a
    message naming why. *)

type precision_leg = {
  label : string;
      (** The report's [precision] field: [f32 | bf16 | f16 | f16-static | f16-gatedN]. *)
  base : string;  (** [f32 | bf16 | f16] — the storage precision, without the gate-leg suffix. *)
  prec : Ir.Ops.prec option;  (** [None] at f32. *)
  static_scale : bool;  (** f16 with a fixed scale: no gate, no host read. *)
  gate_interval : int option;  (** f16 with the fused on-device gate, sampled every N steps. *)
  init_scale : float;
      (** The f16 loss scale to start from — the fixture's [loss_scale] metadata (torch's 65536 when
          absent), overridable with [BENCH_LOSS_SCALE]. It is a workload property: a scale that
          overflows on the first step costs the dynamic legs a few backoff steps (which the parity
          window then sees) and makes the static leg — which never adjusts — diverge outright. *)
}

(** Parses [BENCH_PRECISION] / [BENCH_STATIC_SCALE] / [BENCH_GATE_INTERVAL]. An explicit [base]
    overrides [BENCH_PRECISION]. [runner] prefixes error messages; [training] is {!is_training} of
    the fixture — the gate legs measure the cost of the loss-scaling gate, which only a training
    step has, so on a forward-only fixture they are refused rather than silently ignored. *)
let precision_leg ?(getenv = Stdlib.Sys.getenv_opt) ~runner ~training ?st ?base () =
  let requested = match base with Some _ -> base | None -> getenv "BENCH_PRECISION" in
  let base, prec =
    match requested with
    | None | Some "" | Some "0" | Some "f32" -> ("f32", None)
    | Some "bf16" -> ("bf16", Some Ir.Ops.bfloat16)
    | Some "f16" -> ("f16", Some Ir.Ops.half)
    | Some other -> failwith (runner ^ ": unknown BENCH_PRECISION: " ^ other)
  in
  let static_scale = match getenv "BENCH_STATIC_SCALE" with Some "1" -> true | _ -> false in
  let gate_interval =
    match getenv "BENCH_GATE_INTERVAL" with
    | None | Some "" | Some "0" -> None
    | Some n -> Some (Int.of_string n)
  in
  Option.iter gate_interval ~f:(fun n ->
      if n <= 0 then failwith (runner ^ ": BENCH_GATE_INTERVAL must be a positive integer"));
  let gate_leg = static_scale || Option.is_some gate_interval in
  if gate_leg && not (String.equal base "f16") then
    failwith (runner ^ ": BENCH_STATIC_SCALE / BENCH_GATE_INTERVAL require BENCH_PRECISION=f16");
  if static_scale && Option.is_some gate_interval then
    failwith (runner ^ ": BENCH_STATIC_SCALE and BENCH_GATE_INTERVAL are mutually exclusive");
  if gate_leg && not training then
    failwith
      (runner
     ^ ": BENCH_STATIC_SCALE / BENCH_GATE_INTERVAL measure the loss-scaling gate, which only a \
        training step has; this fixture is forward-only (metadata mode=infer)");
  let label =
    if static_scale then base ^ "-static"
    else match gate_interval with Some n -> Printf.sprintf "%s-gated%d" base n | None -> base
  in
  let init_scale =
    match getenv "BENCH_LOSS_SCALE" with
    | Some s when not (String.is_empty s) -> Float.of_string s
    | _ -> (
        match st with
        | Some st -> Float.of_string (meta_default st "loss_scale" ~default:"65536.")
        | None -> 65536.)
  in
  if Float.(init_scale <= 0.) then failwith (runner ^ ": loss scale must be positive");
  { label; base; prec; static_scale; gate_interval; init_scale }

(** Fail-closed startup guard for runners that do not implement [BENCH_PRECISION] ([bench_conv],
    [bench_conv_diag]; gh-ocannl-2519). Accepts the same cleared/default spellings as
    {!precision_leg} (unset, [""], ["0"], and ["f32"] for [BENCH_PRECISION]; unset, [""], and ["0"]
    for [BENCH_STATIC_SCALE] and [BENCH_GATE_INTERVAL]; unset and [""] for [BENCH_LOSS_SCALE]) so
    [orchestrate.py]'s [cell_env] and shell drivers that clear those variables continue to pass, and
    rejects every other value with a message pointing to [--ocannl_default_prec=...] or the
    [BENCH_PRECISION]-aware runners ([bench_mlp], [bench_gpt]). *)
let require_f32_precision ?(getenv = Stdlib.Sys.getenv_opt) ~runner () =
  let refuse var requested =
    failwith
      (Printf.sprintf
         "%s: %s=%s is not supported (%s only implements f32; pass --ocannl_default_prec=<prec> \
          for uniform precision or use a BENCH_PRECISION-aware runner: bench_mlp, bench_gpt)"
         runner var requested runner)
  in
  (match getenv "BENCH_PRECISION" with
  | None | Some "" | Some "0" | Some "f32" -> ()
  | Some requested -> refuse "BENCH_PRECISION" requested);
  (match getenv "BENCH_STATIC_SCALE" with
  | None | Some "" | Some "0" -> ()
  | Some requested -> refuse "BENCH_STATIC_SCALE" requested);
  (match getenv "BENCH_GATE_INTERVAL" with
  | None | Some "" | Some "0" -> ()
  | Some requested -> refuse "BENCH_GATE_INTERVAL" requested);
  match getenv "BENCH_LOSS_SCALE" with
  | None | Some "" -> ()
  | Some requested -> refuse "BENCH_LOSS_SCALE" requested

(** The report's label of a storage precision: [f32], [bf16], [f16], [f64], else
    {!Ir.Ops.prec_string}. *)
let precision_label prec =
  match prec with
  | Ir.Ops.Single_prec _ -> "f32"
  | Ir.Ops.Bfloat16_prec _ -> "bf16"
  | Ir.Ops.Half_prec _ -> "f16"
  | Ir.Ops.Double_prec _ -> "f64"
  | _ -> Ir.Ops.prec_string prec

(** The storage precision [t]'s value node was compiled at, as {!precision_label} spells it — the
    result line's [storage_precision] (gh-ocannl-1262). A runner hands {!measure_and_emit} its model
    body's output (the logits): every precision leg's storage policy re-precisions that subtree and
    pins only the loss head, so a [BENCH_PRECISION] the runner never applied reads back as the
    precision the cell did run at, where echoing the leg it parsed would agree with the request
    whatever ran. Read once the graph is compiled, when the precision is settled. *)
let storage_precision (t : Tensor.t) = precision_label (Lazy.force t.Tensor.value.Tn.storage_prec)

(** {1 The dominant-kernel instrument's deadline (gh-ocannl-1260)} *)

exception Instrument_over_budget

(** Whether {!with_deadline} can stop work in progress on this platform: POSIX's interval timer
    delivers [SIGALRM], whose handler raises at the next point the runtime polls -- in a sleep, a
    [waitpid] on a compiler, an OCaml loop; not inside a long foreign call, which it interrupts only
    once that call returns. Windows has no interval timer, and there the instrument stops only
    between kernels. *)
let instrument_preemptible = not Stdlib.Sys.win32

(** [with_deadline ~seconds f] runs [f], raising {!Instrument_over_budget} out of it once [seconds]
    have passed (where {!instrument_preemptible}). The raise is one-shot and is disarmed the moment
    [f] returns, so it cannot land after [f] did.

    The process may already hold an interval timer: a driver's cap set as
    [perl -e 'alarm N; exec ...'] survives the [exec], and its [SIGALRM] at the default disposition
    is what ends a cell that outlives the cap. So that timer is read first and given back
    afterwards, with its own disposition and the time it has left: the deadline here is the earlier
    of the two, and a cap that came due meanwhile is re-armed to fire at once, so the cell still
    ends at its cap rather than running on past it with no alarm left. *)
let with_deadline ~seconds f =
  if not instrument_preemptible then f ()
  else
    let set value interval =
      Unix.setitimer Unix.ITIMER_REAL { Unix.it_interval = interval; it_value = value }
    in
    let started = Unix.gettimeofday () in
    let outer = Unix.getitimer Unix.ITIMER_REAL in
    let outer_left = outer.Unix.it_value in
    let deadline = if Float.(outer_left > 0.) then Float.min seconds outer_left else seconds in
    let armed = ref true in
    let previous =
      Stdlib.Sys.signal Stdlib.Sys.sigalrm
        (Stdlib.Sys.Signal_handle
           (fun _ ->
             if !armed then (
               armed := false;
               raise Instrument_over_budget)))
    in
    let outcome =
      try
        ignore (set (Float.max deadline 0.001) 0. : Unix.interval_timer_status);
        let v = f () in
        armed := false;
        Ok v
      with e ->
        armed := false;
        Error e
    in
    ignore (set 0. 0. : Unix.interval_timer_status);
    Stdlib.Sys.set_signal Stdlib.Sys.sigalrm previous;
    (if Float.(outer_left > 0.) then
       let left = outer_left -. (Unix.gettimeofday () -. started) in
       ignore (set (Float.max left 0.001) outer.Unix.it_interval : Unix.interval_timer_status));
    match outcome with Ok v -> v | Error e -> raise e

(** The step shapes of the training legs, before compilation. *)
type train_parts =
  | Plain_step of Asgns.comp  (** One fused routine: f32, bf16, and the f16 static-scale leg. *)
  | Host_gated of Mixed_prec.Loss_scaler.t * Tensor.t * Asgns.comp * Asgns.comp
      (** Gradient routine, host-read checksum gate, optimizer routine (the f16 default). *)
  | Device_gated of Mixed_prec.Loss_scaler.t * Tensor.t * Asgns.comp * int
      (** One routine with the gate on device; the host samples the window checksum every N. *)

(** The step shape of [leg]. f16 without a gate-leg flag is the dynamic host-read gate (its per-step
    device sync is part of what the leg measures); [no_sgd] builds the gradient update alone
    (f32/bf16 only — a debugging shape, not a comparable cell). *)
let train_step_parts ?(setup_for_parallel = false) ?(no_sgd = false) ~leg ~learning_rate loss =
  match leg with
  | { base = "f16"; static_scale = false; gate_interval = Some interval; _ } ->
      let scaler = Mixed_prec.Loss_scaler.create ~init_scale:leg.init_scale () in
      let wflag, comp =
        Mixed_prec.gated_scaled_update ~setup_for_parallel scaler ~learning_rate loss
      in
      Device_gated (scaler, wflag, comp, interval)
  | { base = "f16"; static_scale = false; _ } ->
      let scaler = Mixed_prec.Loss_scaler.create ~init_scale:leg.init_scale () in
      let checksum, grad_comp = Mixed_prec.scaled_grad_update ~setup_for_parallel scaler loss in
      let sgd_comp = Mixed_prec.scaled_sgd_update scaler ~learning_rate loss in
      Host_gated (scaler, checksum, grad_comp, sgd_comp)
  | { base = "f16"; static_scale = true; _ } ->
      (* Scaled backprop and unscaled optimizer as ONE routine, no checksum, no gate, no host read —
         the scale scalars are set once and never adjusted. *)
      let scaler = Mixed_prec.Loss_scaler.create ~init_scale:leg.init_scale () in
      Plain_step
        (Asgns.sequence
           [
             Train.grad_update ~setup_for_parallel ~loss_scale:scaler.Mixed_prec.Loss_scaler.scale
               loss;
             Train.sgd_update ~learning_rate ~grad_unscale:scaler.Mixed_prec.Loss_scaler.unscale
               loss;
           ])
  | _ ->
      let update = Train.grad_update ~setup_for_parallel loss in
      Plain_step
        (if no_sgd then update else Asgns.sequence [ update; Train.sgd_update ~learning_rate loss ])

(** The compiled counterpart of {!train_parts}. A forward-only runner reuses [Plain] for its forward
    routine, so one step driver ({!run_train_step}) serves both modes. *)
type train_routines =
  | Plain of Context.routine
  | Host_gate of Mixed_prec.Loss_scaler.t * Tensor.t * Context.routine * Context.routine
  | Device_gate of Mixed_prec.Loss_scaler.t * Tensor.t * Context.routine * int

type step_shape = [ `Train of train_parts | `Forward of Asgns.comp ]

let compile_default ctx comp bindings = Autotune.untuned_compile ctx comp bindings

(** Compiles a step shape. [tuned] is the runner's autotuning compile (it needs the loss tensor, so
    the runner supplies it). Each leg tunes the routine that carries the work: the
    dynamic-loss-scaling legs keep their step SHAPE — the gate is what they measure — so only the
    gradient/fused routine is tuned and the tiny optimizer routine is compiled plainly, from the
    tuned context so the lineage's compile order is unchanged. The untuned arm is uniform by
    contrast: every routine of the step goes through the model gate when it is enabled. *)
let compile_train_step ~tune ~tuned ctx bindings parts =
  (* gh-ocannl-491: the model-picked untuned default (config [model_default_schedule=true]) — run
     the same benchmark with the gate off vs on for the before/after comparison. Every leg's
     work-carrying routine takes this path when it is not tuned, so the gated (f16) legs compare a
     real model pick against the plain default rather than two identical executions. *)
  let untuned ctx comp = compile_default ctx comp bindings in
  match parts with
  | Plain_step comp ->
      let ctx, routine = if tune then tuned ctx comp else untuned ctx comp in
      (ctx, Plain routine)
  | Host_gated (scaler, checksum, grad_comp, sgd_comp) ->
      let ctx, grad_routine = if tune then tuned ctx grad_comp else untuned ctx grad_comp in
      (* The optimizer routine is not TUNED — timing it is not what this leg measures, and its plain
         compile from the tuned context keeps the lineage's compile order unchanged — but it does
         take the untuned arm's model gate: the leg's reported step time is both routines, so a gate
         that skipped this one would understate its own treatment (and the config reference defines
         the gate over a runner's untuned arm, not over a chosen routine of it). *)
      let ctx, sgd_routine =
        if tune then Context.compile ctx sgd_comp bindings else untuned ctx sgd_comp
      in
      (ctx, Host_gate (scaler, checksum, grad_routine, sgd_routine))
  | Device_gated (scaler, wflag, comp, interval) ->
      let ctx, routine = if tune then tuned ctx comp else untuned ctx comp in
      (ctx, Device_gate (scaler, wflag, routine, interval))

(** Shared benchmark/diagnostic dispatch, including the model-default gate in both modes. *)
let compile_step ~tune ~tuned ctx bindings : step_shape -> Context.t * train_routines = function
  | `Train parts -> compile_train_step ~tune ~tuned ctx bindings parts
  | `Forward comp ->
      let ctx, routine = if tune then tuned ctx comp else compile_default ctx comp bindings in
      (ctx, Plain routine)

(** Every compiled routine, including the conditional optimizer before any step has run. The
    diagnostic inventories compiled work; {!step_routines} filters work observed in a benchmark. *)
let compiled_step_routines = function
  | Plain routine | Device_gate (_, _, routine, _) -> [ routine ]
  | Host_gate (_, _, grad_routine, sgd_routine) -> [ grad_routine; sgd_routine ]

let train_step_bindings = function
  | Plain routine -> routine.Context.bindings
  | Host_gate (_, _, grad_routine, _) -> grad_routine.Context.bindings
  | Device_gate (_, _, routine, _) -> routine.Context.bindings

(** How many times a host-gated step has launched its optimizer routine in this process — the gate
    skips it on a non-finite gradient checksum. {!step_routines} reads it against the count at the
    start of the timed window, so a kernel no measured step launched is not offered as the step's
    dominant one. *)
let host_gated_optimizer_runs = ref 0

(** [!host_gated_optimizer_runs] when the timed window opened; set by {!measure_and_emit}. *)
let optimizer_runs_at_window = ref 0

(** Runs one step of [routines] — a training step, or a forward pass when the runner compiled its
    forward code as [Plain]. The scaled legs thread the context (the scaler overwrites the scale
    tensors), hence the reference. [step] is 0-based. *)
let run_train_step routines ctx_ref ~step =
  match routines with
  | Plain routine -> Train.run !ctx_ref routine
  | Host_gate (scaler, checksum, grad_routine, sgd_routine) ->
      (* The step's launch parameters are assigned on [train_step_bindings] -- the gradient
         routine's -- and the optimizer routine, compiled with the same bindings, takes the same
         values: linking left its own unassigned (gh-ocannl-940). *)
      List.iter sgd_routine.Context.bindings ~f:(fun (sym, cell) ->
          cell := !(Ir.Indexing.find_exn grad_routine.Context.bindings sym));
      let ctx, ran = Mixed_prec.scaled_step ~scaler ~grad_routine ~sgd_routine ~checksum !ctx_ref in
      if ran then Int.incr host_gated_optimizer_runs;
      ctx_ref := ctx
  | Device_gate (scaler, wflag, routine, interval) ->
      let ctx, _window_finite =
        Mixed_prec.gated_step ~scaler ~routine ~window_checksum:wflag ~check_interval:interval ~step
          !ctx_ref
      in
      ctx_ref := ctx

(* The floating-point licences a cell compiled under (gh-ocannl-998): each key's resolved value and
   where it came from, so a report can tell an exact cell from one that ran licensed algebra. *)
let fp_licence_record () =
  List.map
    Ir.Low_level.Fp_licence.(fields (of_config ()))
    ~f:(fun (key, value) ->
      let source =
        match Utils.profile_key_source key with None -> Utils.From_default | Some (_, s) -> s
      in
      (key, value, Utils.config_source_label source))

let percentile sorted p =
  let n = Array.length sorted in
  let idx = Float.to_int (Float.round_nearest (p /. 100. *. Float.of_int (n - 1))) in
  sorted.(idx)

(** {1 Where a tuning session's wall goes (gh-ocannl-834)}

    [BENCH_TIMING_TRACE=1] splits a searching process's wall between candidate timing and everything
    else, without changing what is measured: it only observes {!Autotune}'s seams. Each
    [Autotune.time_routine] call reports one record as it returns
    ({!Autotune.install_timing_call_observer}, gh-ocannl-1263), printed as its calibration probes,
    one call line and one [decision] line -- everything about a call comes from that call's own
    record, so no line depends on the order in which separate seams fired. The call line carries the
    batch depth the call settled on, the launches it dispatched (the warmup, the calibration's and
    [depth] per timed batch the loop itself dispatched, a discarded contention window's included),
    and the wall of its warmup plus calibration (from the pre-dispatch validation to the depth
    decision) and of its timed loop. A call that settles at depth 1 resumes the calibration's
    synchronized singles as its window (gh-ocannl-1074): its line says how many of its batches were
    [reused] -- already dispatched, and counted, as calibration -- and its timed wall is only the
    top-up the caller's [repeats] floor asked for beyond them. Every line also carries the running
    totals, so the last line of a run killed at a cell cap is still a lower bound on the whole — an
    [at_exit] summary would never print there. A call made without failure tagging — the untuned
    control [autotune_log=true] times after a search — is marked [untagged] and counted apart.

    Each candidate the tuner attempts prints an [attempt] line with the elapsed wall, which is how
    far a killed search got; an attempt is a compile unless [autotune_bound_pruning] prunes it
    first. Each search's [baseline] is an attempt too: it fires the attempt seam inside its
    compile's transform, which on a GPU backend refuses it there, before codegen, since it would
    bind no hardware dimension (gh-ocannl-532, gh-ocannl-1340), and [autotune_progress]'s [attempts]
    does not count it, so this count runs one per search ahead of that log's. Every compile a search
    makes -- the baseline's, each candidate's, a replay's, the winner's -- prints a [compile] line
    as it returns ({!Autotune.install_compile_observer}, gh-ocannl-1314): its stage, label and
    verdict, its wall and its phases (lowering, transform, codegen, the vendor compiler, link) and
    how many of its kernels the vendor compiler was given, which is fewer than it rendered where the
    backend reused compiled kernels. A tagged call that raises after its pre-dispatch validation
    returns no record: the trace counts it as raised -- validations started less tagged records
    returned -- and prints a [raised] line as it raises
    ({!Autotune.install_timing_call_raised_observer}, gh-ocannl-2246): its kind, the candidate's
    label ([baseline] for the baseline), the phase tag it left under ([-] for none) and its
    exception as [Printexc] prints it, both quoted as OCaml strings; its ordinal is the running
    count of such lines. A call that raised in its timed window had finished its calibration, so its
    probes and its [decision] follow, marked [of raised <n>] ({!raised_calibration_lines},
    gh-ocannl-2600); one that raised before its calibration finished prints the [raised] line alone.
    The observer fires for exactly the calls the count counts -- a validation started, no record
    returned -- so the summary's counts add up to the number of [raised] lines. The kind is read off
    the exception the observer is handed (gh-ocannl-2330): a budget-stopped or hopeless window
    ({!Autotune.Timing_stopped}, {!Autotune.Timing_hopeless}) is [unranked], the search working as
    designed, and the summary tallies those apart; any other exception (a classified launch or
    synchronization failure the search survives) is [failed], and a summary with any says INCOMPLETE
    with their count, since that call's cost is in no total. An unranked window's batches are in no
    total either, so its tally states their wall, from each validation's start to its raise, for a
    reading of the session's split to add to the timing side.

    The [decision] line carries the policy's own metadata (gh-ocannl-1199): the search phase, the
    exit that chose the depth, the fitted fixed and marginal costs and the fit's verdict, what the
    post-calibration bounds changed, the probe budget used and the admission verdict, so diagnosing
    a refusal needs no parser that reimplements the calibration; [results.jsonl] carries the same
    settle and admission per arm as counts ({!Autotune.report}'s [timing_decisions]). What is not
    counted: the cc backend's in-kernel fork/joins per launch are a property of each candidate's
    rendering, so a launch count bounds them only together with the candidate's parallel-region
    count. *)

(** {1 A search cut short (gh-ocannl-1388)}

    [BENCH_TUNE_CUT_AFTER=N] keeps the readings of each search's first [N] admitted timing windows
    and refuses every later one, through {!Autotune.on_candidate_measured}: a refused reading counts
    as a contended window, so the search goes on compiling and attempting its candidates but crowns
    among the first [N] timed. That is the search a budget or a contended box cuts short, and with
    [N = 1] it shows the floor a search's first candidate sets: on CUDA and HIP the seeded untuned
    plan, which the tuner seeds first. A search starts at its [baseline] attempt, which resets the
    count. The cut is visible in the result line: each [tune] arm's [timings_contended] counts every
    window after the first [N]. *)
let install_search_cut () =
  match Stdlib.Sys.getenv_opt "BENCH_TUNE_CUT_AFTER" with
  | None -> ()
  | Some raw ->
      let n =
        match Int.of_string_opt (String.strip raw) with
        | Some n when n >= 1 -> n
        | _ -> failwith ("BENCH_TUNE_CUT_AFTER must be a positive integer; found: " ^ raw)
      in
      Stdio.eprintf "bench: every search crowns among its first %d admitted timing(s)\n%!" n;
      let admitted = ref 0 in
      let prev_attempt = Autotune.Seam.get Autotune.on_candidate_attempt in
      ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label ->
        if String.equal label "baseline" then admitted := 0;
        prev_attempt label );
      let prev_measured = Autotune.Seam.get Autotune.on_candidate_measured in
      Autotune.Seam.set Autotune.on_candidate_measured @@ fun ~label ~digest ms ->
      let ms = prev_measured ~label ~digest ms in
      Int.incr admitted;
      if !admitted <= n then ms else Float.nan

let timing_trace_on = ref false

(** Marks the end of the measured compile (the search, when tuning) on a traced run, so a cell cut
    off after it -- in the fixture reinjection or the timed steps -- is not read as a search that
    was still going. *)
let trace_search_done ~compile_s =
  if !timing_trace_on then
    Stdlib.Printf.eprintf "timing-trace: search done: compile_s %.3f\n%!" compile_s

(* What a calibration decided, from the policy's own metadata: the search phase, what chose the
   depth, the fit it rested on, what bounded it and the probe budget used. *)
let decision_text (d : Autotune.batch_decision) =
  let ms = Printf.sprintf "%.6f" in
  let opt o ~f = Option.value_map o ~default:"-" ~f in
  let fit =
    opt d.fit ~f:(fun (f : Autotune.affine_fit) ->
        let verdict =
          match f.verdict with
          | Fit_unordered -> "unordered"
          | Fit_unreadable -> "unreadable"
          | Fit_nonpositive_marginal -> "nonpositive_marginal"
          | Fit_negative_fixed -> "negative_fixed"
          | Fit_fixed_dominated -> "fixed_dominated"
          | Fit_base_crossing -> "base_crossing"
          | Fit_boundary_floor -> "boundary_floor"
          | Fit_shallower_crossing -> "shallower_crossing"
          | Fit_deeper_crossing -> "deeper_crossing"
        in
        Printf.sprintf "%s (depths %d/%d, fixed %s ms, marginal %s ms)" verdict f.base_depth
          f.probe_depth (ms f.fixed_ms) (ms f.marginal_ms))
  in
  Printf.sprintf
    "phase %s, %s, depth %d by %s (cap %d, target %.1f ms, estimated wall %s ms), fit %s, %d \
     cap-directed probes, bounded from %s, fallback from %s, rescue %s, probes %d of %d (%.3f of \
     %.0f ms%s)"
    (opt d.phase ~f:Fn.id) (Autotune.timing_string d.timing) d.depth
    (Autotune.batch_settle_name d.settle)
    d.cap d.target_ms (opt d.estimated_wall_ms ~f:ms) fit d.cap_directed_probes
    (opt d.bounded_from ~f:Int.to_string)
    (opt d.fallback_from ~f:Int.to_string)
    (opt d.rescue ~f:(fun (depth, min_ms) -> Printf.sprintf "depth %d min %s ms" depth (ms min_ms)))
    d.probes Autotune.queue_calibration_max_probes d.probe_wall_ms
    Autotune.queue_calibration_wall_ms
    (if d.budget_spent then ", spent" else "")

(** The [decision] line of a traced timing call (gh-ocannl-1199): the decision behind the call line
    printed just before it ({!Autotune.timing_call}'s [decision]) and the admission verdict on its
    window. Pure, so a test pins it against the decision taken. *)
let decision_line ~call d (v : Autotune.window_verdict) =
  Printf.sprintf "timing-trace: decision %d: %s, %s%s%s" call (decision_text d)
    (Autotune.batch_admission_name v.admission)
    (if v.retried then " after a retry" else "")
    (* gh-ocannl-1558: the co-tenant verdict a CPU backend's window was attributed by; absent under
       the dispersion-only policy, so a GPU line reads as before. *)
    (match v.host_load with
    | None -> ""
    | Some (Quiet cores) -> Printf.sprintf ", host load quiet (%.2f foreign cores)" cores
    | Some (Cotenant cores) -> Printf.sprintf ", host load co-tenant (%.2f foreign cores)" cores
    | Some Unavailable -> ", host load unavailable")

let probe_text (probe : Autotune.calibration_probe) =
  let role =
    match probe.role with
    | Provisional_probe -> "provisional"
    | Validation_probe -> "validation"
    | Confirmation_probe -> "confirmation"
    | Stall_retry_probe -> "stall_retry"
    | Crossing_probe -> "crossing"
    | Rescue_probe -> "rescue"
  in
  Printf.sprintf "role %s, depth %d, %d batches, min %.6f ms, wall %.6f ms" role probe.depth
    probe.runs probe.min_ms probe.wall_ms

(** The lines after the [raised] line of ordinal [raised]: the calibration that call had finished
    (gh-ocannl-2600), its probes and then its decision, which has no admission verdict since the
    window raised. Each names the ordinal, so none reads as a returned call's. *)
let raised_calibration_lines ~raised (c : Autotune.completed_calibration) =
  List.map c.completed_probes ~f:(fun probe ->
      Printf.sprintf "timing-trace: calibration probe of raised %d: %s" raised (probe_text probe))
  @ [
      Printf.sprintf "timing-trace: decision of raised %d: %s, window raised" raised
        (decision_text c.completed_decision);
    ]

let install_timing_trace () =
  if env_flag "BENCH_TIMING_TRACE" then begin
    timing_trace_on := true;
    (* Monotonic, like every timing path in this harness: a search runs for tens of minutes, and a
       wall-clock step inside it would skew every interval the trace reports. *)
    let now () = Mtime.Span.to_float_ns (Mtime_clock.elapsed ()) /. 1e9 in
    let t0 = now () in
    let calls = ref 0 and attempts = ref 0 and launches = ref 0 and untagged = ref 0 in
    (* Calls whose window resumed the calibration's singles, and the batches those windows
       reused. *)
    let reusing_calls = ref 0 and reused_batches = ref 0 in
    (* Pre-dispatch validations started, and the tagged calls that returned a record. A tagged call
       that raised after its validation returns none, so the difference counts exactly those calls,
       whose warmup, calibration and any timed batches are in no total -- by count, so no order in
       which the seams fire can move it. Both counts are this domain's -- the records reach only
       this domain's observer, and the preflight seam is per domain too ({!Autotune.Seam}) -- so a
       search in another domain moves neither. *)
    let preflights = ref 0 and tagged = ref 0 in
    (* gh-ocannl-2330: of those raised calls, the unranked windows -- cut as hopeless or stopped by
       the budget -- told apart by the exception the raised-call observer is handed, never by its
       printed text. The search reads them as unranked, not as failures, so the summary tallies them
       apart and INCOMPLETE counts the rest. Their wall -- from the validation's start to the raise,
       the warmup, calibration and batches they dispatched -- is summed apart too, since no total
       holds it: a reading of the session's split adds it to the timing side. *)
    let unranked = ref 0 and unranked_s = ref 0. and preflight_at = ref Float.nan in
    let raised () = !preflights - !tagged in
    let failed () = raised () - !unranked in
    let calib_s = ref 0. and timed_s = ref 0. in
    let depths = Hashtbl.create (module Int) in
    let pr fmt = Stdlib.Printf.kfprintf Stdlib.flush Stdlib.stderr fmt in
    let prev_attempt = Autotune.Seam.get Autotune.on_candidate_attempt in
    ( Autotune.Seam.set Autotune.on_candidate_attempt @@ fun label ->
      Int.incr attempts;
      pr "timing-trace: attempt %d at %.1fs: %s\n" !attempts (now () -. t0) label;
      prev_attempt label );
    let compiles = ref 0 and compile_s = ref 0. and device_s = ref 0. in
    let kernels = ref 0 and kernels_compiled = ref 0 in
    Autotune.install_compile_observer (fun (r : Autotune.compile_record) ->
        let c = r.compile_cost in
        Int.incr compiles;
        compile_s := !compile_s +. r.compile_wall_s;
        device_s := !device_s +. Option.value c.device_s ~default:0.;
        kernels := !kernels + c.kernels;
        kernels_compiled := !kernels_compiled + c.kernels_compiled;
        pr
          "timing-trace: compile %d at %.1fs: %s %S %s, %.3f s (lower %.3f, floor %.6f, transform \
           %.3f, codegen %.3f, device %s, link %.3f), %d of %d kernels compiled | totals: %d \
           compiles, %.2f s, device %.2f s, %d of %d kernels compiled\n"
          !compiles
          (now () -. t0)
          r.compile_stage r.compile_attempt r.compile_verdict r.compile_wall_s c.lower_s c.floor_s
          c.transform_s (Ir.Compile_cost.codegen_s c)
          (Option.value_map c.device_s ~default:"none" ~f:(Printf.sprintf "%.3f"))
          c.link_s c.kernels_compiled c.kernels !compiles !compile_s !device_s !kernels_compiled
          !kernels);
    let prev_preflight = Autotune.Seam.get Autotune.on_candidate_preflight in
    ( Autotune.Seam.set Autotune.on_candidate_preflight @@ fun name ->
      Int.incr preflights;
      preflight_at := now ();
      prev_preflight name );
    let raised_lines = ref 0 in
    Autotune.install_timing_call_raised_observer (fun (r : Autotune.timing_call_raised) ->
        Int.incr raised_lines;
        let kind =
          match r.raised_exn with
          | Autotune.Timing_hopeless _ | Autotune.Timing_stopped ->
              Int.incr unranked;
              unranked_s := !unranked_s +. (now () -. !preflight_at);
              "unranked"
          | _ -> "failed"
        in
        pr "timing-trace: raised %d at %.1fs: %s %S in phase %s: %S\n" !raised_lines
          (now () -. t0)
          kind r.raised_label
          (Option.value_map r.raised_phase ~default:"-" ~f:(fun p ->
               Sexp.to_string (Ir.Schedule_outcome.sexp_of_phase p)))
          (Stdlib.Printexc.to_string r.raised_exn);
        Option.iter r.raised_calibration ~f:(fun c ->
            List.iter (raised_calibration_lines ~raised:!raised_lines c) ~f:(pr "%s\n")));
    Autotune.install_timing_call_observer (fun (c : Autotune.timing_call) ->
        List.iter c.calibration_probes ~f:(fun probe ->
            pr "timing-trace: calibration probe: %s\n" (probe_text probe));
        let depth = c.decision.depth in
        let dispatched (w : Autotune.timed_window) = depth * (w.samples - w.reused) in
        (* The warmup, the calibration, and every batch the timed loop dispatched itself -- a
           discarded contention window's included. *)
        let n =
          1 + c.calibration_launches + dispatched c.window
          + Option.value_map c.discarded_window ~default:0 ~f:dispatched
        in
        Int.incr calls;
        if c.tagged then Int.incr tagged else Int.incr untagged;
        if c.window.reused > 0 then Int.incr reusing_calls;
        reused_batches := !reused_batches + c.window.reused;
        launches := !launches + n;
        calib_s := !calib_s +. (c.setup_ms /. 1e3);
        timed_s := !timed_s +. (c.timed_ms /. 1e3);
        Hashtbl.update depths depth ~f:(fun k -> 1 + Option.value k ~default:0);
        pr
          "timing-trace: call %d at %.1fs: depth %d, %d batches (%d reused)%s, %d launches, calib \
           %.1f ms%s, timed %.1f ms (median batch %.3f ms, spread %.2fx) | totals: %d calls, %d \
           launches, calib %.2f s (%d calls untagged), timed %.2f s, %d calls failed, %d windows \
           unranked, %d calls reused %d batches\n"
          !calls
          (now () -. t0)
          depth c.window.samples c.window.reused
          (Option.value_map c.discarded_window ~default:"" ~f:(fun w ->
               Printf.sprintf " after a discarded window of %d" w.samples))
          n c.setup_ms
          (if c.tagged then "" else " (untagged call)")
          c.timed_ms c.window.median_wall_ms c.window.spread !calls !launches !calib_s !untagged
          !timed_s (failed ()) !unranked !reusing_calls !reused_batches;
        pr "%s\n" (decision_line ~call:!calls c.decision c.window_verdict));
    Stdlib.at_exit (fun () ->
        let hist =
          Hashtbl.to_alist depths
          |> List.sort ~compare:(fun (a, _) (b, _) -> Int.compare a b)
          |> List.map ~f:(fun (d, k) -> Printf.sprintf "%dx%d" k d)
          |> String.concat ~sep:" "
        in
        pr
          "timing-trace: summary: %.1fs wall, %d candidate attempts, %d timing calls, %d launches, \
           calib %.2f s (%d calls untagged), timed %.2f s; depth histogram (calls x depth): %s; %d \
           calls reused %d calibration batches as their window%s%s\n"
          (now () -. t0)
          !attempts !calls !launches !calib_s !untagged !timed_s hist !reusing_calls !reused_batches
          (if !unranked = 0 then ""
           else
             Printf.sprintf
               "; %d unranked timing windows (cut as hopeless or stopped by the budget), %.6f s, \
                in none of these totals"
               !unranked !unranked_s)
          (if failed () = 0 then ""
           else
             Printf.sprintf
               "; INCOMPLETE: %d tagged timing calls raised after validation, and their cost is in \
                none of these totals"
               (failed ())))
  end

(** {1 Placement A/B arms in the emitted result (gh-ocannl-546)}

    A per-arm search outcome that never reaches the result line is invisible in every end-to-end
    number the sweep reports: a tensorized candidate can win its arm and then be discarded whole
    when the other arm ships, and the only trace is an [OCANNL_AUTOTUNE_LOG] stderr stream that a
    successful cell throws away. So each arm's crowned candidate — its label, whether it tensorizes,
    and how the best {e timed} tensorized candidate compares — is collected here and emitted with
    the measurement, where `results.jsonl` keeps it.

    {!Train.tune_placements} calls [report] once per arm, arm A (default placements) first. Arms are
    named in arrival order, so one collector describes one placement A/B — every step shape in
    {!compile_train_step} tunes exactly one routine.

    Which arm {e shipped} is recorded from {!Train.tune_placements}' own [on_ship] callback
    (gh-ocannl-638) rather than re-derived from the arms' [best_ms]. The derivation was only ever
    valid while nothing could override the timing comparison — config [tune_ship_arm] now can, and
    under it the derived answer would name the arm the search preferred while the result line's
    losses came from the other one, which is the single fact a forced-arm measurement is run to
    establish. It also never described a flip-refined result (["flip"]), which is not an arm at all.
    The derivation is kept as the fallback for a caller that reports arms without wiring [on_ship].
*)

type tune_arms = {
  mutable arm_reports : Autotune.report list; (* reverse order *)
  mutable shipped : string option;
  mutable placement_replay : bool option;
  mutable shipped_digest : string option;
      (** The rest of [on_ship]'s record (gh-ocannl-1438): whether the placement was replayed from
          the placement-decision store, and the shipped search's [source_digest]. *)
  mutable ship_substituted : bool option;
  mutable substituted_from : string option;
      (** Whether no measured schedule shipped ([Train.shipped]'s [ship_substituted],
          gh-ocannl-1559), and the [best_label] of the crown the substitute replaced -- [None] when
          nothing was substituted, or on the last resort, which replaced no search's crown. *)
  mutable searches : int;
  mutable replays : int;
  mutable no_searches : int;
  mutable shipped_mma : Ir.C_syntax.mma_summary option;
      (** The census of the routine(s) this cell actually times (gh-ocannl-626), recorded by
          {!collect_shipped}. Kept apart from the arms' because the crowned candidate of an arm is
          not always the shipped artifact — see {!collect_shipped}. *)
  mutable shipped_grid : Ir.C_syntax.grid_summary option;
      (** The same routines' Grid census (gh-ocannl-1702), recorded beside [shipped_mma]. *)
}

let tune_arms () =
  {
    arm_reports = [];
    shipped = None;
    placement_replay = None;
    shipped_digest = None;
    ship_substituted = None;
    substituted_from = None;
    searches = 0;
    replays = 0;
    no_searches = 0;
    shipped_mma = None;
    shipped_grid = None;
  }

(** Counts one reported search by its provenance (gh-ocannl-644). Kept separate from {!collect_arm}
    because a search this process ran is a search whether or not it was one of the placement arms:
    {!Train.tune_placements}' flip refinements report through its [flip_report] and must {e not}
    enter [arm_reports] (their arrival order would misname the arms in {!tune_json}), yet a flip
    search loads this process with accumulated modules and buffers exactly like an arm search does —
    which is the whole reason the two-pass protocol exists. A caller that runs any search whose
    outcome it does not otherwise collect should still route it here.

    A report is counted by matching its [Autotune.outcome] (gh-ocannl-677), which is what makes the
    third bucket visible: under [autotune_search=false] — the reproducible profile — and on a
    pre-search failure, a call neither searches nor replays, having shipped the untuned default.
    Such an arm must not be counted as a search: it would fail the sweep's provenance gate on both
    passes of a tuned cell, and there is nothing wrong with either. Nor as a replay: it carries no
    tuned artifact to credit the row with. Counting it explicitly is what lets the sweep state the
    third case instead of recovering it from two counters that are both zero. *)
let collect_search t (r : Autotune.report) =
  match r.Autotune.outcome with
  (* [Searched_replay_fallback] is defensive here: [Train.tune_placements] searches through
     [Autotune.tune_deferred] and reports a replay substitution via [ship_substituted] instead. *)
  | Autotune.Searched | Autotune.Searched_untimed | Autotune.Searched_budget_fallback
  | Autotune.Searched_replay_fallback | Autotune.Search_died _ | Autotune.Abandoned _ ->
      t.searches <- t.searches + 1
  | Autotune.Cache_replay | Autotune.Abandonment_replay _ -> t.replays <- t.replays + 1
  | Autotune.Search_disabled | Autotune.Pre_search_failure _ | Autotune.Lineage_refused _ ->
      t.no_searches <- t.no_searches + 1

let collect_arm t (r : Autotune.report) =
  collect_search t r;
  t.arm_reports <- r :: t.arm_reports

let collect_ship t (s : Train.shipped) =
  t.shipped <- Some s.Train.ship_arm;
  t.placement_replay <- Some s.Train.ship_replayed;
  t.shipped_digest <-
    Option.bind s.Train.ship_report ~f:(fun r ->
        Option.some_if (not (String.is_empty r.Autotune.source_digest)) r.Autotune.source_digest);
  t.ship_substituted <- Some s.Train.ship_substituted;
  t.substituted_from <-
    (if s.Train.ship_substituted then
       Option.bind s.Train.ship_report ~f:(fun r ->
           Option.some_if (not (String.is_empty r.Autotune.best_label)) r.Autotune.best_label)
     else None)

(** Census of all compiled step routines, including a host-gated optimizer before execution. Unlike
    the dominant-kernel filter, this describes compiled work, not which gates passed. *)
let step_census routines =
  Ir.C_syntax.merge_mma_summaries
    (List.map (compiled_step_routines routines) ~f:(fun r -> r.Context.mma))

(** The Grid census of the same routines (gh-ocannl-1702), concatenated as
    {!Ir.C_syntax.with_compile_census} nests compiles: the loops in order, the pool available when
    any compile had it. *)
let step_grid_census routines =
  let grids = List.map (compiled_step_routines routines) ~f:(fun r -> r.Context.grid) in
  let sum f = List.sum (module Int) grids ~f in
  {
    Ir.C_syntax.loops = List.concat_map grids ~f:(fun g -> g.Ir.C_syntax.loops);
    pool = List.exists grids ~f:(fun g -> g.Ir.C_syntax.pool);
    pool_rendered = sum (fun g -> g.Ir.C_syntax.pool_rendered);
    serial = sum (fun g -> g.Ir.C_syntax.serial);
  }

(** A Grid census as {!Bench_json.grid_census} carries it. *)
let grid_wire (g : Ir.C_syntax.grid_summary) =
  {
    Bench_json.pool = g.Ir.C_syntax.pool;
    loops = List.length g.Ir.C_syntax.loops;
    pool_rendered = g.Ir.C_syntax.pool_rendered;
    serial = g.Ir.C_syntax.serial;
    rendered_serially = Autotune.grid_rendered_serially g;
    summary = Ir.C_syntax.grid_summary_string g;
  }

let mma_wire (m : Ir.C_syntax.mma_summary) =
  ( Ir.C_syntax.tensorization_name m.Ir.C_syntax.tensorization,
    m.Ir.C_syntax.statements,
    m.Ir.C_syntax.scalar_fallbacks )

(** Records what the artifact this cell TIMES actually emitted (gh-ocannl-626). Every runner calls
    it with the routines it goes on to step, right after compiling them.

    This is deliberately not derived from the arm reports, and overrides them downstream, because a
    crowned arm candidate is not always the shipped artifact. Two ways they come apart, both live: a
    gh-555 flip refinement that beats the A/B winner ships under [on_ship "flip"] and is not an arm
    at all (flip reports stay out of [arm_reports] — their arrival order would misname the arms), so
    an arm lookup finds nothing and the cell would report no census; and on the [timing_ctx] path
    {!Autotune.tune} recompiles the winner in the production context and falls back to the untuned
    default when that replay is rejected or lands unparallelized, so the arm describes a schedule
    that was discarded. In both cases the arm's label can claim tensorized over a routine that
    emitted no mma, which is the exact failure this whole field exists to prevent — so the fact is
    taken from the compiled routine, which cannot be wrong about itself. *)
let collect_shipped t routines =
  t.shipped_mma <- Some (step_census routines);
  t.shipped_grid <- Some (step_grid_census routines)

(** Whether this process ran a schedule search rather than replaying cached winners throughout — the
    [searched] field of the result line. See {!measure_and_emit}. *)
let searched t = t.searches > 0

(** A report's settle-by-admission counts (gh-ocannl-1263) as {!Bench_json.tune_arm} takes them, in
    Autotune's own spellings. *)
let timing_decisions_wire decisions =
  List.map decisions ~f:(fun (settle, admission, calls) ->
      (Autotune.batch_settle_name settle, Autotune.batch_admission_name admission, calls))

let named_arms t =
  (* Arms are named by arrival order on a cold run, which reports both. A placement-store replay
     (gh-ocannl-786) reports exactly one search -- the shipped placement's -- so a lone report is
     named by what [on_ship] said shipped rather than as an arm A it may not be. *)
  match (List.rev t.arm_reports, t.shipped) with
  | [ r ], Some what -> [ (what, r) ]
  | reports, _ ->
      List.mapi reports ~f:(fun i r -> (Printf.sprintf "%c" (Char.of_int_exn (65 + i)), r))

(** One stderr line per placement arm: its crowned candidate and how the beam finals decided it
    ({!Autotune.crown_fields}), then which placement shipped. The result line's [tune] object
    carries each arm's [best_label] but not the finals, and a flip refinement that shipped is no
    arm, so the [shipped] name is printed beside them. Prints nothing for an untuned cell. *)
let trace_crowns t =
  match named_arms t with
  | [] -> ()
  | named ->
      List.iter named ~f:(fun (name, r) ->
          Stdio.eprintf "bench: tune arm %s %s\n%!" name (Autotune.crown_fields r));
      Option.iter t.shipped ~f:(Stdio.eprintf "bench: tune shipped=%s\n%!")

(** The [tune] JSON object, or [None] when no arm reported (an untuned cell). Times are
    milliseconds, and a time that was never measured is [null], not [inf]: [best_ms] is [infinity]
    when an arm timed nothing at all (every candidate failed and the GPU baseline was not
    dispatched) and [mma_best_ms] when it timed no tensorized candidate. Those are exactly the runs
    whose evidence this object exists to preserve, so they must not be the runs whose result line
    fails to parse.

    Every time here is a reading of the tuner's configured {!Autotune.timing_mode}, and nothing in
    the line records which one (gh-ocannl-755). Under the default [queued] they are per-launch
    steady-state times and comparable with the step timings beside them; under
    [autotune_timing= isolated] each carries one host submit/sync round trip, which on a sub-100-us
    kernel is tens of percent to 2x, varying per candidate. So a [best_ms] is only comparable across
    result lines taken under the same setting, and never against [step_ms] or [queued_step_ms]
    unless it was queued.

    An arm that terminated on a failure carries [terminal_failure] and is {e never} the shipped one,
    whatever its pre-failure [best_ms] says (gh-ocannl-550): the search raised, so no routine was
    compiled from it — [Train.tune_placements] ranks it at [infinity] and this attribution follows
    the same rule rather than re-deriving a winner from times alone.

    Each arm also records its outcome [state] — the {!Autotune.outcome_name} of what it did about
    searching — and the object totals the three provenance buckets over every search this process
    reported ([searches] / [replays] / [no_searches], flip refinements included). That is the
    per-arm detail behind the result line's [searched] field (gh-ocannl-644): a cell can be mixed —
    one arm cached, the other searched because its half of the A/B was never cached — and only the
    per-arm breakdown says which. The legacy [searched] and [cache_hit] booleans stay in the wire
    format for artifacts and readers that predate gh-ocannl-677; [state] is the one that names the
    outcome, [no_searches] the one that spares a reader deriving the third case from two zeros. *)
let tune_json t =
  match named_arms t with
  | [] -> None
  | named ->
      let shipped =
        match t.shipped with
        | Some what -> what
        | None ->
            List.fold named ~init:None ~f:(fun acc (name, (r : Autotune.report)) ->
                if Option.is_some (Autotune.terminal_failure r) then acc
                else
                  match acc with
                  | Some (_, best) when Float.( <= ) best r.best_ms -> acc
                  | _ -> Some (name, r.best_ms))
            |> Option.value_map ~default:"?" ~f:fst
      in
      let arm (name, (r : Autotune.report)) =
        let searched, cache_hit =
          match r.Autotune.outcome with
          | Autotune.Searched | Autotune.Searched_untimed | Autotune.Searched_budget_fallback
          | Autotune.Searched_replay_fallback | Autotune.Search_died _ | Autotune.Abandoned _ ->
              (true, false)
          | Autotune.Cache_replay | Autotune.Abandonment_replay _ -> (false, true)
          | Autotune.Search_disabled | Autotune.Pre_search_failure _ | Autotune.Lineage_refused _ ->
              (false, false)
        in
        Bench_json.tune_arm ~name
          ~state:(Autotune.outcome_name r.Autotune.outcome)
          ~searched ~cache_hit
          ~timing:(Autotune.timing_string r.Autotune.timing)
          ~rounds_run:r.Autotune.rounds_run ~beam_width:r.Autotune.beam_width
          ~budget_cut:r.Autotune.budget_cut ~budget_s:r.Autotune.budget_s
          ~call_budget_s:r.Autotune.call_budget_s ~call_share_s:r.Autotune.call_share_s
          ~timings_contended:r.Autotune.timings_contended
          ~timings_unbatched:r.Autotune.timings_unbatched
          ~timings_unreadable:r.Autotune.timings_unreadable
          ~timing_decisions:(timing_decisions_wire r.Autotune.timing_decisions)
          ~best_ms:r.Autotune.best_ms ~best_label:r.Autotune.best_label
          ~tensorized:r.Autotune.best_tensorized
          ~tensorization:
            (Option.map r.Autotune.best_tensorization ~f:Ir.C_syntax.tensorization_name)
          ~mma_statements:r.Autotune.best_mma_statements
          ~mma_scalar_fallbacks:r.Autotune.best_mma_scalar_fallbacks
          ~mma_seeded:r.Autotune.mma_candidates ~mma_timed:r.Autotune.mma_timed
          ~mma_best_ms:r.Autotune.mma_best_ms
          ~grid_asked:(Autotune.schedule_asks_grid r.Autotune.best_schedule)
          ~grid_census:(Option.map r.Autotune.best_grid ~f:grid_wire)
          ~grid_serial_timed:(List.length r.Autotune.grid_serial_timed)
          ~terminal_failure:
            (Option.map (Autotune.terminal_failure r) ~f:(fun tf -> tf.Autotune.detail))
      in
      Some
        (Bench_json.tune_object ~shipped ?placement_replay:t.placement_replay
           ?shipped_digest:t.shipped_digest ?ship_substituted:t.ship_substituted
           ?substituted_from:t.substituted_from ~searches:t.searches ~replays:t.replays
           ~no_searches:t.no_searches
           ~shipped_mma:(Option.map t.shipped_mma ~f:mma_wire)
           ?grid:(Option.map t.shipped_grid ~f:grid_wire)
           ~arms:(List.map named ~f:arm) ())

let floats_of_gen g =
  let n = Array.fold (Bigarray.Genarray.dims g) ~init:1 ~f:( * ) in
  let a1 = Bigarray.reshape_1 g n in
  Array.init n ~f:(Bigarray.Array1.get a1)

(* Stable-name token matching: a param matches a fixture key when every required token appears among
   the underscore-separated tokens of its stable label name. *)
let tensor_label_name tn = Stdlib.Format.asprintf "%a" Tn.pp_label_name tn
let tokens_of dn = String.split dn ~on:'_' |> List.filter ~f:(Fn.non String.is_empty)

let matches ~required dn =
  let toks = tokens_of dn in
  List.for_all required ~f:(fun t -> List.mem toks t ~equal:String.equal)

(** [inject ctx st loss mapping] overwrites each param of [loss] with the fixture tensor whose
    required tokens all appear in the param's stable label name. [mapping]: (fixture_key, required
    tokens). Every param must match exactly one mapping entry (and sizes must agree). Params
    matching no entry are left at their initialization (pass them deliberately!). *)
let inject ctx st loss mapping =
  Set.fold loss.Tensor.params ~init:ctx ~f:(fun ctx p ->
      let tn = p.Tensor.value in
      let dn = tensor_label_name tn in
      match List.filter mapping ~f:(fun (_, required) -> matches ~required dn) with
      | [] -> failwith ("bench: no fixture entry matches param " ^ dn)
      | [ (key, _) ] ->
          let values = floats_of_gen (St.to_float32 st key) in
          let n = Tn.num_elems tn in
          if n <> Array.length values then
            failwith
              (Printf.sprintf "bench: %s has %d elems but fixture %s has %d" dn n key
                 (Array.length values));
          Context.set_values ctx tn values
      | ms ->
          failwith
            ("bench: param " ^ dn ^ " matches multiple fixture entries: "
            ^ String.concat ~sep:", " (List.map ms ~f:fst)))

(** The scratch lineage a tuned cell's search compiles and times its candidates on: a fresh root
    context, so the search's training-step executions never touch the cell's own weights, holding
    the FIXTURE's weights — the ones the timed steps train — rather than the init draw
    [Train.init_params] leaves there (gh-ocannl-1557). A crown is a time on the timing context's
    values. On cifar_resnet/cc the default-placements arm inlines the ReLU and max-pool backward
    selects into its consumer nests, where they compile to data-dependent branches, and its shipped
    routine ran 23% slower on the fixture weights than on the init draw it had been crowned on; the
    materialize-all arm, which evaluates each select once per element, moved by 3%. The search's own
    training steps still drift the scratch weights (one fixed batch, thousands of steps), so on such
    code a crown stays a few percent optimistic. [BENCH_TUNE_SCRATCH_WEIGHTS=init] keeps the init
    draw, the pre-gh-1557 search, so the A/B stays reproducible from one build
    ([benchmarks/gh1557_cells.sh]). *)
let tuning_scratch st loss mapping bindings =
  let scratch = Train.init_params (Context.auto ()) bindings loss in
  match Stdlib.Sys.getenv_opt "BENCH_TUNE_SCRATCH_WEIGHTS" with
  | None | Some ("" | "fixture") -> inject scratch st loss mapping
  | Some "init" -> scratch
  | Some other -> failwith ("BENCH_TUNE_SCRATCH_WEIGHTS must be fixture or init; found: " ^ other)

(** Every param of [loss] with the values [ctx] holds for it: one weight set for {!weight_swap}. *)
let param_values ctx loss =
  Set.to_list loss.Tensor.params
  |> List.map ~f:(fun p -> (p.Tensor.value, Context.get_values ctx p.Tensor.value))

(** [BENCH_WEIGHT_SWAP=<blocks>]: the number of blocks per weight set {!weight_swap} times, or
    [None] when unset (the benchmark protocol runs instead). The conv runner reads the block length
    from [BENCH_WEIGHT_SWAP_STEPS] (default 20 steps). *)
let weight_swap_blocks () =
  match Stdlib.Sys.getenv_opt "BENCH_WEIGHT_SWAP" with
  | None | Some "" -> None
  | Some s -> (
      match Int.of_string_opt s with
      | Some b when b > 0 -> Some b
      | _ -> failwith ("BENCH_WEIGHT_SWAP must be a positive block count; found: " ^ s))

(** Diagnostic (gh-ocannl-1622): does one compiled training step's time follow the VALUES it runs
    on? Times the SAME routine in one process on each of [sets] (named weight sets of the step's
    params, e.g. the [Train.init_params] draw and the fixture's), in [blocks] rounds of
    [steps_per_block] steps per set, the order alternating per round (AB BA AB ...) and every param
    restored to its set before each block, so the routine, the process and the run's drift are the
    same for every set. One warm-up block per set precedes the rounds. Prints a [weight-swap:] line
    per set (per-step p10 and p50 over its blocks, ms) and the p50 ratio of every later set to the
    first. Not part of the benchmark protocol: a measurement window's diagnostic, run alone.

    On cifar_resnet/cc the default-placements step inlines the ReLU and max-pool backward selects
    into the nests consuming them; spelled as short-circuiting [?:] they compiled to data-dependent
    branches, and the step ran 23% slower on the fixture weights than on the init draw while the
    materialize-all step moved 3% (gh-ocannl-1557). This is the in-process form of that comparison.
*)
let weight_swap ~blocks ~steps_per_block ~ctx ~routine ~sets ~prepare_step =
  let ctx = ref ctx in
  let set_weights values =
    List.iter values ~f:(fun (tn, vs) -> ctx := Context.set_values !ctx tn vs);
    Context.sync !ctx
  in
  let time_block values =
    set_weights values;
    let t0 = Unix.gettimeofday () in
    for step = 0 to steps_per_block - 1 do
      prepare_step ~step;
      Train.run !ctx routine
    done;
    Context.sync !ctx;
    (Unix.gettimeofday () -. t0) *. 1000. /. Float.of_int steps_per_block
  in
  List.iter sets ~f:(fun (_, values) -> ignore (time_block values : float));
  let times = List.map sets ~f:(fun (name, _) -> (name, ref [])) in
  for round = 0 to blocks - 1 do
    let order = if round % 2 = 0 then sets else List.rev sets in
    List.iter order ~f:(fun (name, values) ->
        let ms = time_block values in
        let acc = List.Assoc.find_exn times name ~equal:String.equal in
        acc := ms :: !acc)
  done;
  let p50s =
    List.map times ~f:(fun (name, acc) ->
        let sorted = Array.of_list !acc in
        Array.sort sorted ~compare:Float.compare;
        let p10 = percentile sorted 10. and p50 = percentile sorted 50. in
        Stdio.printf "weight-swap: %s blocks=%d steps/block=%d p10=%.3f p50=%.3f ms\n%!" name blocks
          steps_per_block p10 p50;
        (name, p50))
  in
  match p50s with
  | (first, base) :: rest ->
      List.iter rest ~f:(fun (name, p50) ->
          Stdio.printf "weight-swap: ratio p50 %s/%s = %.4f\n%!" name first (p50 /. base))
  | [] -> ()

let dump_params loss =
  Set.iter loss.Tensor.params ~f:(fun p ->
      let tn = p.Tensor.value in
      Stdio.printf "param %a dims [%s]\n" Tn.Debug_name.output (Tn.debug_name tn)
        (String.concat ~sep:";"
           (Array.to_list (Ir.Indexing.Dims.map (Lazy.force tn.Tn.dims) ~f:Int.to_string))))

(** Captures [comp]'s optimized lowering, the input every diagnostic below works from. Supplying a
    [?lowered_transform] bypasses the default annotator, so the routine this links is the
    unscheduled serial form — for a large graph that is the whole working set in one work-item's
    stack frame, and on HIP the gh-ocannl-533 scratch validator declines it (gpt2_mini's forward
    asks for 163,856 B). The lowering is captured inside the transform, i.e. before codegen and
    link, so a typed rejection costs nothing here: the routine is discarded either way. An untyped
    failure still propagates. *)
let capture_lowering ctx comp bindings =
  let stash = ref None in
  let outcome =
    Context.compile_outcome
      ~lowered_transform:(fun opt ->
        stash := Some opt;
        Ok (Ir.Low_level.Scheduled.whole opt))
      ~provenance:Ir.Schedule_outcome.User_schedule ctx comp bindings
  in
  (match (outcome, !stash) with
  | Ok _, Some _ -> ()
  | Ok _, None -> failwith "capture_lowering: the backend did not invoke lowered_transform"
  (* Failed before the transform ran: no lowering to keep, so nothing to continue with. *)
  | Error failure, None -> Ir.Schedule_outcome.raise_failure failure
  | Error (Ir.Schedule_outcome.Fatal _ as failure), Some _ ->
      Ir.Schedule_outcome.raise_failure failure
  | Error (Ir.Schedule_outcome.Classified classified), Some _ ->
      Stdio.printf "note: the unscheduled whole-routine form does not link here (%s)\n%!"
        (Ir.Schedule_outcome.detail_of_cause classified.Ir.Schedule_outcome.cause));
  Option.value_exn ~here:[%here] !stash

(** Diagnostic: prints the default fission-pipeline segment census for the captured lowered routine
    — per segment its kind, launch geometry and schedule size, and per top-level nest the loop
    extents (with axis-type letters) and written tensor nodes ([!] materialized, [~] routine-local).
    Used by the [bench_*_diag] runners; not part of the benchmark protocol. *)
let print_census ?promote_locals ~backend ~limits ~static_indices opt =
  let module LL = Ir.Low_level in
  let module Sched = Ir.Schedule in
  let stmt_detail plc stmt =
    let loops = ref [] and writes = ref [] and zeros = ref [] in
    let rec code (llc : LL.t) =
      match llc with
      | LL.Noop | LL.Comment _ | LL.Declare_local _ | LL.Staged_compilation _ | LL.Workgroup_barrier
      | LL.Tile_mma _ ->
          ()
      | LL.Seq (a, b) ->
          code a;
          code b
      | LL.For_loop { from_; to_; body; axis; _ } ->
          loops :=
            ( to_ - from_ + 1,
              match axis with
              | LL.Serial -> "s"
              | LL.Grid -> "G"
              | LL.Workgroup -> "W"
              | LL.Workgroup_reduce -> "R"
              | LL.Vectorized -> "v"
              | LL.Unrolled -> "u" )
            :: !loops;
          code body
      | LL.Scan_loop { from_; to_; body; _ } ->
          loops := (to_ - from_ + 1, "scan") :: !loops;
          code body
      | LL.Zero_out tn -> zeros := tn :: !zeros
      | LL.Set { tn; _ } -> writes := tn :: !writes
      | LL.Set_dynamic { tn; _ } -> writes := tn :: !writes
      | LL.Set_from_vec { tn; _ } -> writes := tn :: !writes
      | LL.Set_local _ -> ()
      | LL.If { body; _ } -> code body
    in
    code stmt;
    let tn_s tn =
      Stdlib.Format.asprintf "%a%s(%d)" Tn.Debug_name.pp (Tn.debug_name tn)
        (if Tn.equal_decision (Tn.Placements.seal_node plc tn) Tn.On_device then "!" else "~")
        (Tn.num_elems tn)
    in
    let loops_s =
      String.concat ~sep:"," (List.rev_map !loops ~f:(fun (n, k) -> Printf.sprintf "%d%s" n k))
    in
    let ws = List.dedup_and_sort ~compare:Tn.compare (!writes @ !zeros) in
    if List.is_empty ws && String.is_empty loops_s then None
    else
      Some (Printf.sprintf "loops[%s] w:%s" loops_s (String.concat ~sep:" " (List.map ws ~f:tn_s)))
  in
  let gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend) in
  let promote_locals = Option.value promote_locals ~default:gpu in
  let preset o = if gpu then Sched.default_gpu ~limits o else Sched.cpu_preset o in
  let zero_sched tns = if gpu then Sched.zero_expansion ~limits tns else [] in
  (* The default pipeline's own merge rule (gh-ocannl-1126), or this reconstructs another one. *)
  let keep_mapping = Sched.fission_keep_mapping ~is_gpu:gpu ~limits in
  let segs =
    Sched.fission_scheduled ~promote_locals ?keep_mapping ~preset ~zero_sched ~static_indices opt
  in
  Stdio.printf "default pipeline: %d segments\n" (List.length segs);
  List.iteri segs ~f:(fun i (kind, pre, sched, post) ->
      let dims = LL.launch_dims post.LL.llc in
      let np = Array.fold dims.grid ~init:1 ~f:( * ) * Array.fold dims.block ~init:1 ~f:( * ) in
      let stmts = List.length (LL.flat_lines [ post.LL.llc ]) in
      let kind_s = match kind with `Normal -> "N" | `Zeros -> "Z" | `Solo -> "S" in
      Stdio.printf "  seg%-3d %s threads=%-8d grid=[%d;%d;%d] block=[%d;%d;%d] ops=%d stmts=%d\n" i
        kind_s np dims.grid.(0) dims.grid.(1) dims.grid.(2) dims.block.(0) dims.block.(1)
        dims.block.(2) (List.length sched) stmts;
      let plc = pre.LL.optimize_ctx.LL.placements in
      List.iter (LL.flat_lines [ pre.LL.llc ]) ~f:(fun stmt ->
          match stmt_detail plc stmt with Some s -> Stdio.printf "        %s\n" s | None -> ()));
  Stdio.Out_channel.flush Stdio.stdout

(** Diagnostic companion to the [BENCH_SR_SITES] site listing (gh-ocannl-484 task 3): {e why} the
    accumulations that are absent from it were rejected. [Autotune.split_reduce_sites] returns only
    the reduction loops that clear its extent floor {e and} probe [Op_legal], and the two are
    indistinguishable from the listing alone — which left "find out why the conv-gradient
    accumulations are rejected" as the open question of the CUDA leg. This prints every low-output
    write with its enclosing loop nest and, per enclosing serial loop, the
    {!Ir.Schedule.op_legality} verdict of splitting that loop, so a missing site names the
    recognizer rule that rejected it. Used by the [bench_*_diag] runners; not part of the benchmark
    protocol. *)
let print_split_reduce_verdicts opt =
  let module LL = Ir.Low_level in
  let module Sched = Ir.Schedule in
  let module Idx = Ir.Indexing in
  (* The same output-parallelism bound the detector uses, so this probe covers exactly the writes it
     considers — a write above the bound is out of the family's scope by design, not by
     rejection. *)
  let out_max = 4096 in
  Stdio.printf "split-reduce probe (writes with <= %d cells):\n" out_max;
  let rec walk enclosing (llc : LL.t) =
    match llc with
    | LL.Seq (a, b) ->
        walk enclosing a;
        walk enclosing b
    | LL.If { body; _ } -> walk enclosing body
    | LL.For_loop { index; from_; to_; body; axis; _ } ->
        walk (enclosing @ [ (index, to_ - from_ + 1, axis) ]) body
    | (LL.Set { tn; _ } | LL.Set_dynamic { tn; _ }) as stmt ->
        let cells = try Tn.num_elems tn with _ -> 0 in
        if cells >= 1 && cells <= out_max then (
          Stdio.printf "  w:%a(%d) loops[%s]\n" Tn.Debug_name.output (Tn.debug_name tn) cells
            (String.concat ~sep:","
               (List.map enclosing ~f:(fun (s, n, ty) ->
                    Printf.sprintf "%s=%d%s" (Idx.symbol_ident s) n
                      (match ty with LL.Serial -> "s" | _ -> "p"))));
          List.iter enclosing ~f:(fun (s, n, ty) ->
              if LL.equal_axis_type ty LL.Serial then
                let verdict =
                  match Sched.split_reduce ~axis:s ~target:tn ~num_blocks:2 with
                  | op, _, _, _ -> (
                      (* gh-ocannl-537: distinguish the rejection an interchange removes (seeding
                         hoists these and re-probes) from the ones that end the site. *)
                      let hoist () =
                        match Sched.split_reduce_hoist opt op with
                        | [] -> ""
                        | syms ->
                            " [hoistable: "
                            ^ String.concat ~sep:"," (List.map syms ~f:Idx.symbol_ident)
                            ^ "]"
                      in
                      match Sched.op_legality opt op with
                      | Sched.Op_legal -> "LEGAL"
                      | Sched.Op_illegal m -> "illegal: " ^ m ^ hoist ()
                      | Sched.Op_unknown m -> "unknown: " ^ m ^ hoist ())
                  | exception Invalid_argument m -> "raised: " ^ m
                in
                Stdio.printf "      axis %s extent %d -> %s\n" (Idx.symbol_ident s) n
                  (String.substr_replace_all verdict ~pattern:"\n" ~with_:" "));
          (* gh-ocannl-1414: the detector's fallback merges the two outermost reduction loops (the
             loops the cell does not mention); the coalescing's own verdict on them, as lowered. *)
          let idcs =
            match stmt with
            | LL.Set { idcs; _ } | LL.Set_dynamic { idcs; _ } -> idcs
            | _ -> Idx.Index_vec.empty
          in
          match
            List.filter enclosing ~f:(fun (s, _, _) ->
                not (Idx.Index_vec.exists idcs ~f:(Idx.axis_index_mentions_symbol s)))
          with
          | (o, p, _) :: (i, q, _) :: _ ->
              let verdict =
                match Sched.op_legality opt (fst (Sched.coalesce ~outer:o ~inner:i)) with
                | Sched.Op_legal -> "LEGAL"
                | Sched.Op_illegal m -> "illegal: " ^ m
                | Sched.Op_unknown m -> "unknown: " ^ m
              in
              Stdio.printf "      coalesce %s*%s extent %d -> %s\n" (Idx.symbol_ident o)
                (Idx.symbol_ident i) (p * q)
                (String.substr_replace_all verdict ~pattern:"\n" ~with_:" ")
          | _ -> ())
    | _ -> ()
  in
  walk [] opt.LL.llc;
  Stdio.Out_channel.flush Stdio.stdout

(** The nodes a kernel writes, deduplicated — the label per-segment tables name a kernel by. *)
let writes_of (llc : Ir.Low_level.t) =
  let module LL = Ir.Low_level in
  let writes = ref [] in
  let rec code (l : LL.t) =
    match l with
    | LL.Noop | LL.Comment _ | LL.Declare_local _ | LL.Staged_compilation _ | LL.Workgroup_barrier
    | LL.Set_local _ ->
        ()
    (* A tile multiply-accumulate writes its accumulator block: without this a tensorized kernel
       whose only store is the [Tile_mma] -- a q/k/v projection's, say -- is listed as writing
       nothing, and the per-kernel table cannot say which kernel it is (gh-ocannl-728). *)
    | LL.Tile_mma { d = tn, _; _ } -> writes := tn :: !writes
    | LL.Seq (a, b) ->
        code a;
        code b
    | LL.For_loop { body; _ } | LL.If { body; _ } | LL.Scan_loop { body; _ } -> code body
    | LL.Zero_out tn | LL.Set { tn; _ } | LL.Set_dynamic { tn; _ } | LL.Set_from_vec { tn; _ } ->
        writes := tn :: !writes
  in
  code llc;
  List.dedup_and_sort ~compare:Tn.compare !writes

(** Why a kernel timed on its own has no time: its compile alone was refused ([Declined], the
    classified refusal's detail), or it compiled and ran but none of its timing calls was admitted
    ([Untimed], with the session's {!Bench_retime.spread}: host contention or an unbatched
    calibration, {!Autotune.admitted_timing_ms}). The rows say which, so a refused reading is never
    reported as a compile that failed, nor ranked. *)
type hermetic_failure = Declined of string | Untimed of Bench_retime.spread

let hermetic_failure_detail = function
  | Declined detail -> detail
  | Untimed s ->
      Printf.sprintf "none of its %d timing calls was admitted" (s.Bench_retime.admitted + s.refused)

(** The timing calls per kernel: [calls]; else [BENCH_RETIME_CALLS] when set
    ({!Bench_retime.calls_of_env}, which refuses a malformed count); else
    {!Bench_retime.min_readings} (4), the fewest that state a range. Not a shipped routine's default
    6: a call costs a calibrated window of at least 16 batches whatever the kernel's size (up to 64
    of ~10 ms on a fast one), so on a 178-kernel [gpt2_mini_train] step on Metal six calls a kernel
    took the instrument 3 s per kernel, about 545 s of its 600 s budget (gh-ocannl-1694). *)
let kernel_calls calls =
  match calls with
  | Some c -> c
  | None -> (
      match Stdlib.Sys.getenv_opt "BENCH_RETIME_CALLS" with
      | Some _ -> Bench_retime.calls_of_env ()
      | None -> Bench_retime.min_readings)

(** How a per-kernel table states its numbers, for its header: the median of [calls] timing calls
    with their range, in per-launch milliseconds under the configured [autotune_timing]. *)
let kernel_timing_legend ~backend ~calls timing =
  let quality =
    match (backend, timing) with
    | "metal", Autotune.Isolated -> "; screening-grade on Metal"
    | _ -> ""
  in
  Printf.sprintf "median of %d timing calls with their range, ms per launch, autotune_timing=%s%s"
    calls (Autotune.timing_string timing) quality

(** One kernel timed on its own (gh-ocannl-1694): [compile ()] compiles it as a routine of its own,
    which is run once and then re-timed by {!Bench_retime.retime} -- [calls] independent
    {!Autotune.time_routine} calls under the configured [autotune_timing] (queued by default: a
    calibrated batch of launches per synchronization, so the reading is a per-launch time with the
    submit/sync round trip amortized, the quantity a search ranks candidates by), summarized as
    their median and range ({!Bench_retime.spread}), beside the mode those calls were made under as
    the re-timing returns it (gh-ocannl-1860) -- in the context that compile returned, and that
    context is released afterwards (it is a leaf: nothing is compiled from it). [bind] sets the
    routine's static indices before it runs; the timing calls then measure it at
    {!Autotune.set_test_bindings}' representative values, as the tuner does, and restore [bind]'s.
    Until gh-ocannl-1694 this was one min-of-20 of synchronized launches, a single minimum whose
    launch and sync floor dominated the many kernels under ~50 us.

    A segment compiled hermetically is not the segment as the full routine runs it: alone it keeps
    the whole per-thread working set that the full pipeline's promotions relieve, and on HIP the
    gh-ocannl-533 scratch validator declines it (gpt2_mini's cross-entropy head asks for 163,856 B
    per work-item). That is a limitation of the instrument, not of the workload, so a classified
    refusal comes back as [Error (Declined detail)] and the caller carries on with the other
    segments; so does a kernel no timing call of which was admitted, as [Error (Untimed spread)]. A
    kernel with fewer than {!Bench_retime.min_readings} admitted readings keeps its median, with its
    range unstated (NaN). An untyped failure still propagates: [User_schedule] provenance keeps the
    instrument honest about compiler bugs. *)
let with_hermetic ~bind compile ~f =
  match compile () with
  | Error (Ir.Schedule_outcome.Fatal _ as failure) -> Ir.Schedule_outcome.raise_failure failure
  | Error (Ir.Schedule_outcome.Classified classified) ->
      Error (Declined (Ir.Schedule_outcome.detail_of_cause classified.Ir.Schedule_outcome.cause))
  | Ok (ctx, routine) ->
      f ctx routine ~run_once:(fun () ->
          bind routine;
          Train.run ctx routine;
          Context.sync ctx)

let time_hermetic ?calls ~bind compile =
  with_hermetic ~bind compile ~f:(fun ctx routine ~run_once ->
      Exn.protect
        ~finally:(fun () -> Context.release ctx)
        ~f:(fun () ->
          run_once ();
          let timing, readings =
            Bench_retime.retime ~calls:(kernel_calls calls) [ (ctx, routine) ]
          in
          let spread = Bench_retime.spread_of (List.hd_exn readings) in
          if spread.Bench_retime.admitted = 0 then Error (Untimed spread)
          else Ok (timing, spread, routine)))

(** A per-kernel row's time: the median, then {!Bench_retime.bounds_fields}' range and admission
    count, the spelling every runner's re-timed line uses ([ms_lo=.. ms_hi=.. ms_retimed=a/c]). *)
let kernel_time_fields (s : Bench_retime.spread) =
  Printf.sprintf "%.4f ms %s" s.Bench_retime.ms (Bench_retime.bounds_fields ~name:"ms" s)

(** The row label of a kernel with no time: [DECLINED] for a refused compile, [UNTIMED] for a
    refused reading. *)
let hermetic_failure_label = function Declined _ -> "DECLINED" | Untimed _ -> "UNTIMED"

let dedup_preserve_order xs =
  let seen = Hash_set.create (module String) in
  List.filter xs ~f:(fun x ->
      if Hash_set.mem seen x then false
      else (
        Hash_set.add seen x;
        true))

(** Volatility census string with deduplicated {!Ir.C_syntax.Volatile_rmw_reads} target identifiers
    appended in emission order when [volatile_rmw_reads > 0]. *)
let volatility_field (summary : Ir.C_syntax.volatility_summary) =
  let base = Ir.C_syntax.volatility_summary_string summary in
  if summary.volatile_rmw_reads <= 0 then base
  else
    let targets =
      dedup_preserve_order
        (List.filter_map summary.entries ~f:(fun (_, site) ->
             match site with Ir.C_syntax.Volatile_rmw_reads ident -> Some ident | _ -> None))
    in
    if List.is_empty targets then base
    else Printf.sprintf "%s [%s]" base (String.concat ~sep:", " targets)

(** An as-written lowering preserves the segment's zeros. Supply an identity transform too, since
    omitting the transform would run the default scheduler again. *)
let compile_scheduled_segment ~ctx ~bindings ~name (seg : Ir.Low_level.optimized) =
  let provenance = Ir.Schedule_outcome.User_schedule in
  Result.bind
    (Context.compile_lowered_outcome
       ~lowered_transform:(fun o -> Ok (Ir.Low_level.Scheduled.whole o))
       ~provenance ctx
       (Context.lowering_as_written ~name ~bindings seg))
    ~f:(Context.link_outcome ~provenance)

(** Diagnostic: per-segment (approximately per-layer) times of the default fission pipeline, each by
    {!time_hermetic} ([calls] timing calls per segment, default {!kernel_calls}). Run the full step
    once before calling so segment inputs are populated; timing mutates segment outputs (and
    re-accumulates accumulators), so restore any state that matters afterwards. [bind] binds the
    routine's static indices (e.g. the batch index). These reconstructed segments retain zeros that
    GPU compilation may elide from the shipped kernels. The [bench_*_diag] runners use this
    diagnostic. For the kernels a benchmark cell actually shipped, see {!dominant_kernel}. *)
let time_segments ?promote_locals ?calls ~backend ~limits ~static_indices ~ctx ~bindings ~bind opt =
  let calls = kernel_calls calls in
  let module LL = Ir.Low_level in
  let module Sched = Ir.Schedule in
  let gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend) in
  let promote_locals = Option.value promote_locals ~default:gpu in
  let preset o = if gpu then Sched.default_gpu ~limits o else Sched.cpu_preset o in
  let zero_sched tns = if gpu then Sched.zero_expansion ~limits tns else [] in
  (* The default pipeline's own merge rule (gh-ocannl-1126), or this reconstructs another one. *)
  let keep_mapping = Sched.fission_keep_mapping ~is_gpu:gpu ~limits in
  let segs =
    Sched.fission_scheduled ~promote_locals ?keep_mapping ~preset ~zero_sched ~static_indices opt
  in
  Stdio.printf "segment times (%s):\n"
    (kernel_timing_legend ~backend ~calls (Bench_retime.configured_timing ()));
  let total = ref 0. in
  let declined = ref 0 in
  (* Per-segment tensorization, straight off each compiled routine (gh-ocannl-626): this table is
     where a per-kernel number is read, so it is where "this kernel emitted tensor cores" has to be
     legible. Without it a segment that declined its [Tile_mma] is indistinguishable here from one
     that ran on tensor cores, and the per-kernel attribution is what a measurement campaign
     quotes. *)
  let censuses = ref [] in
  List.iteri segs ~f:(fun i (kind, pre, _sched, post) ->
      let kind_s = match kind with `Normal -> "N" | `Zeros -> "Z" | `Solo -> "S" in
      let ws =
        String.concat ~sep:" "
          (List.map (writes_of pre.LL.llc) ~f:(fun tn ->
               Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
      in
      (* The full step already owns its fragments in [ctx]. Compile just this segment. *)
      let compile () =
        compile_scheduled_segment ~ctx ~bindings ~name:(Printf.sprintf "bench_segment_%d" i) post
      in
      match time_hermetic ~calls ~bind compile with
      | Error failure ->
          Int.incr declined;
          Stdio.printf "  seg%-3d %s %s (%s)  w:%s\n" i kind_s (hermetic_failure_label failure)
            (hermetic_failure_detail failure) ws
      | Ok (_timing, spread, routine) ->
          total := !total +. spread.Bench_retime.ms;
          censuses := routine.Context.mma :: !censuses;
          (* The volatility census beside the tensorization one (gh-ocannl-782/820): on Metal the
             compiler-bug workaround uses volatile device reads inside a serial accumulation. A
             segment timing that looks unexpectedly slow should therefore be read together with how
             many accumulation sites carry those reads. *)
          Stdio.printf "  seg%-3d %s %s  mma:%s  vol:%s  w:%s\n" i kind_s
            (kernel_time_fields spread)
            (Ir.C_syntax.mma_summary_string routine.Context.mma)
            (volatility_field routine.Context.volatility)
            ws);
  Stdio.printf "  total (sum of per-segment medians): %.4f ms%s\n" !total
    (if !declined = 0 then ""
     else
       Printf.sprintf " (INCOMPLETE: %d of %d segments declined or untimed)" !declined
         (List.length segs));
  let all = Ir.C_syntax.merge_mma_summaries !censuses in
  if all.Ir.C_syntax.scalar_fallbacks > 0 then
    Stdio.printf
      "  WARNING: %d of %d Tile_mma statements across these segments rendered the lane-0 scalar \
       fallback — those segment times are NOT tensorized timings \
       (--ocannl_schedule_log_declines=true names the rule)\n"
      all.Ir.C_syntax.scalar_fallbacks all.Ir.C_syntax.statements;
  Stdio.Out_channel.flush Stdio.stdout

(** {1 The dominant kernel's %-of-peak (gh-ocannl-1006)}

    The report's per-cell attainment column. Every kernel the step SHIPPED ([Context.routine]'s
    [segments] — for a tuned cell the searched winner's, which re-lowering the computation would not
    reproduce) is timed on its own -- screened with one timing call, the slowest few then re-timed
    with a median and range ({!dominant_kernel}); the slowest is the dominant kernel, and
    {!Bench_json.dominant_kernel_object} scores its [Ir.Cost_model.analyze] counts against the
    envelope ceiling matched to it. Dominance is by measured time, not by the model's roofline
    bound: the column exists partly to check the model, and choosing by its prediction would be
    circular.

    What the instrument costs and why it is still on for every cell: one compile per kernel, one run
    and one timing call (a warmup, a calibration and a window of at least 16 batches, about half a
    second whatever the kernel's size; gh-ocannl-1694), then {!kernel_calls} calls for each of at
    most {!Bench_retime.screen_at_most} candidates (gh-ocannl-1763), after the timed steps (so none
    of it is in the step times or the memory column), which on a many-kernel workload is a visible
    share of a cell's wall time -- {!dominant_kernel_budget_s} bounds it. [BENCH_DOMINANT_KERNEL=0]
    turns it off, and the result line then carries [null]. *)

let dominant_kernel_enabled () =
  match Stdlib.Sys.getenv_opt "BENCH_DOMINANT_KERNEL" with Some "0" -> false | _ -> true

(** The dominant-kernel instrument's wall-clock budget, in seconds (gh-ocannl-1260):
    [BENCH_DOMINANT_KERNEL_BUDGET_S], a positive number, default
    {!default_dominant_kernel_budget_s}.

    The instrument runs after the whole measurement has been paid for, and on a many-kernel step (a
    C compile per kernel on [cc], a seq-1024 training step anywhere) it can outlast the workload --
    long enough to eat the cell's cap, which the driver then reports as a timed-out cell with no
    result line at all. Past its budget it stops and reports ["no-kernel"], instrument over budget,
    and the cell keeps its result. The default is generous next to a typical instrument (seconds on
    a GPU, a minute or two for a cc kernel table) and well inside the sweeps' 1800 s cell caps; a
    driver with a tighter cap sets it lower. A malformed value fails the cell before it measures
    anything ({!measure_and_emit} reads it up front), never after. *)
let default_dominant_kernel_budget_s = 600.

let dominant_kernel_budget_s () =
  match Stdlib.Sys.getenv_opt "BENCH_DOMINANT_KERNEL_BUDGET_S" with
  | None | Some "" -> default_dominant_kernel_budget_s
  | Some s -> (
      match Float.of_string_opt s with
      | Some b when Float.(is_finite b && b > 0.) -> b
      | _ ->
          failwith ("BENCH_DOMINANT_KERNEL_BUDGET_S must be a positive number of seconds, got " ^ s)
      )

(** [BENCH_KERNEL_TABLE=1] (gh-ocannl-1002): {!dominant_kernel} also prints every kernel it timed on
    stderr -- one line per shipped segment with its median time and range ({!time_hermetic}), launch
    geometry, tensorization census and written nodes -- and a closing line with the instrument's own
    wall time. *)
let kernel_table_enabled () = env_flag "BENCH_KERNEL_TABLE"

(** The routine's shipped kernels in the form the replay and cost-model instruments take: placed as
    they shipped, and no longer revisable. *)
let open_segments (routine : Context.routine) = List.map routine.segments ~f:Ir.Low_level.reopen

(** The segment order of the compiled step, shared by its census and timing instruments. *)
let shipped_kernels routines =
  List.concat_map routines ~f:(fun routine ->
      List.map (open_segments routine) ~f:(fun seg -> (routine, seg)))

(** Compile the shipped IR itself: re-lowering from the step's context loses routine-local
    intermediates, and re-segmenting before it need not reproduce the pipeline that shipped. *)
let compile_shipped_kernel ~ctx ~bindings ~i (shipped : Context.routine) seg =
  let bind (r : Context.routine) =
    List.iter r.Context.bindings ~f:(fun (sym, cell) ->
        Option.iter
          (List.Assoc.find shipped.Context.bindings sym ~equal:Ir.Indexing.equal_static_symbol)
          ~f:(fun v -> cell := !v))
  in
  let compile () =
    compile_scheduled_segment ~ctx ~bindings
      ~name:(Printf.sprintf "%s__kernel%d" shipped.Context.name i)
      seg
  in
  (bind, compile)

(** Renderer-independent tensor identifiers written by [seg] ({!Ir.Tnode.pp_label_name},
    gh-ocannl-2538), one entry per distinct {!Ir.Tnode.uid} (parallel to {!written_tensor_ids}) so a
    kernel writing two distinct nodes with the same label keeps both writers in the census. *)
let written_tensor_names seg = List.map (writes_of seg.Ir.Low_level.llc) ~f:tensor_label_name

(** Per-run {!Ir.Tnode.uid} identifiers written by [seg], parallel 1-to-1 with
    {!written_tensor_names} (gh-ocannl-2538). *)
let written_tensor_ids seg = List.map (writes_of seg.Ir.Low_level.llc) ~f:(fun tn -> tn.Tn.uid)

(* The rendered text is all a node's namespace offers. A user's node in a namespace of its own reads
   as compiler-minted here. *)
let in_default_namespace (tn : Tn.t) =
  String.equal (Stdlib.Format.asprintf "%a" Tn.Namespace.pp tn.namespace) Tn.default_namespace

(** Stable writer-identity key for matching a segment across two compilations of the same tensor
    graph (e.g. [bench_metal_select --step-segments]).

    - Shared graph writers ({!Ir.Tnode.default_namespace}) are keyed by their {!Ir.Tnode.uid}, so
      two distinct tensors sharing a stable label (such as separate [relu] nodes) never collide.
    - Compiler-minted global writers (non-default namespace with {!Ir.Cost_model.global_in}, such as
      {!Ir.Schedule.split_reduce_rewrite}'s [On_device] [tile] partials) receive fresh UIDs on each
      compile, so they are keyed structurally by [(namespace, label, storage_prec, dims)] together
      with the sorted UIDs of any shared graph writers in [routine_segments] whose segment mentions
      the minted buffer (tying a partials pass to its combine target even when two targets share a
      label).
    - Non-global compiler-minted scratch/staging buffers ([Local] or workgroup-shared) are excluded.
    - Returns [""] when the segment has neither shared graph writers nor compiler-minted global
      writers. *)
let segment_writer_key ?(routine_segments = []) (seg : Ir.Low_level.optimized) =
  let consumer_uids minted_tn =
    List.concat_map routine_segments ~f:(fun other ->
        if
          (not (phys_equal other seg))
          && Ir.Low_level.code_mentions_tn ~merge_buffer:true minted_tn other.Ir.Low_level.llc
        then
          List.filter_map (writes_of other.Ir.Low_level.llc) ~f:(fun w ->
              if in_default_namespace w then Some w.Tn.uid else None)
        else [])
    |> List.dedup_and_sort ~compare:Int.compare
  in
  let dims_str tn =
    String.concat_array ~sep:"x" (Ir.Indexing.Dims.map (Lazy.force tn.Tn.dims) ~f:Int.to_string)
  in
  let key_of_writer tn =
    if in_default_namespace tn then Some (Printf.sprintf "u:%d" tn.Tn.uid)
    else if Ir.Cost_model.global_in seg tn then
      let consumers =
        match consumer_uids tn with
        | [] -> ""
        | uids -> "->" ^ String.concat ~sep:"+" (List.map uids ~f:Int.to_string)
      in
      Some
        (Stdlib.Format.asprintf "g:%a:%a:%s:%s%s" Tn.Namespace.pp tn.Tn.namespace
           (Tn.Label.pp ~sep:".") tn.Tn.label
           (Ir.Ops.prec_string (Lazy.force tn.Tn.storage_prec))
           (dims_str tn) consumers)
    else None
  in
  writes_of seg.Ir.Low_level.llc |> List.filter_map ~f:key_of_writer
  |> List.sort ~compare:String.compare |> String.concat ~sep:","

(** Non-global on-chip scratch or staging buffers written by [seg] (gh-ocannl-2538). *)
let scratch_tensor_names seg =
  dedup_preserve_order
    (List.filter_map (writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
         if Ir.Cost_model.global_in seg tn then None else Some (tensor_label_name tn)))

(** Label names shared by two or more distinct tensor nodes ([Tnode.uid]) across [kernels]
    (gh-ocannl-2538). *)
let ambiguous_tensor_names kernels =
  let uids_by_name = Hashtbl.create (module String) in
  List.iter kernels ~f:(fun (_, seg) ->
      List.iter (writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
          let name = tensor_label_name tn in
          let uids =
            Hashtbl.find_or_add uids_by_name name ~default:(fun () -> Hash_set.create (module Int))
          in
          Hash_set.add uids tn.Tn.uid));
  let ambiguous = Hash_set.create (module String) in
  Hashtbl.iteri uids_by_name ~f:(fun ~key ~data ->
      if Hash_set.length data > 1 then Hash_set.add ambiguous key);
  ambiguous

let segment_launch_geometry seg =
  let d = Ir.Low_level.launch_dims seg.Ir.Low_level.llc in
  { Bench_json.grid = Array.copy d.grid; block = Array.copy d.block }

let segment_geometry seg =
  let d = Ir.Low_level.launch_dims seg.Ir.Low_level.llc in
  let dims a = String.concat_array ~sep:";" (Array.map a ~f:Int.to_string) in
  Printf.sprintf "grid=[%s] block=[%s]" (dims d.grid) (dims d.block)

(** A segment's cost-model counts ([s], {!Ir.Cost_model.analyze} of its code) with the byte counts
    restricted to GLOBAL memory (gh-ocannl-1444, gh-ocannl-1520): [per_node], [read_bytes] and
    [write_bytes] keep only the nodes {!Ir.Cost_model.global_in} places in global memory --
    workgroup-shared tiles and thread-private scratch stay on chip and are left out, so a staged
    kernel is not charged its staging twice against a DRAM ceiling. The op count and the opacity
    flag are the whole kernel's, as analyzed. The one accounting behind both the kernel table's
    [io:] field ({!segment_io}) and the dominant kernel's [bytes] ({!dominant_kernel_record}). *)
let global_counts seg (s : Ir.Cost_model.summary) =
  let module CM = Ir.Cost_model in
  let per_node = List.filter s.CM.per_node ~f:(fun (tn, _) -> CM.global_in seg tn) in
  let sum f = List.sum (module Int) per_node ~f:(fun (_, fp) -> f fp) in
  {
    s with
    CM.per_node;
    read_bytes = sum (fun fp -> fp.CM.fp_read_bytes);
    write_bytes = sum (fun fp -> fp.CM.fp_write_bytes);
  }

(** A segment's global-memory traffic, {!global_counts}: [io:<read>/<written>] bytes, the distinct
    cells each global node's accesses touch times its element size. A trailing [~] marks a count
    that is an upper bound (an approximate access image among the global nodes), a trailing [?] code
    the model cannot see (an [opaque] kernel, whose counts may under-count). *)
let segment_io seg =
  let module CM = Ir.Cost_model in
  let g = global_counts seg (CM.analyze seg.Ir.Low_level.llc) in
  Printf.sprintf "io:%d/%d%s%s" g.CM.read_bytes g.CM.write_bytes
    (if CM.footprint_approximate g then "~" else "")
    (if g.CM.opaque then "?" else "")

(** Diagnostic census of the segments actually compiled, including gradient zeroing, backward and
    optimizer kernels for a training step. IDs match {!time_shipped_segments}. *)
let print_shipped_census ?(out = Stdio.stdout) routines =
  let kernels = shipped_kernels routines in
  Stdio.Out_channel.fprintf out "shipped pipeline: %d segments\n" (List.length kernels);
  List.iteri kernels ~f:(fun i (_, seg) ->
      Stdio.Out_channel.fprintf out "  seg%-3d %s stmts=%d w:%s\n" i (segment_geometry seg)
        (List.length (Ir.Low_level.flat_lines [ seg.Ir.Low_level.llc ]))
        (String.concat ~sep:" "
           (List.map (writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
                Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))));
  Stdio.Out_channel.flush out

(** One timing loop and row format for both the standalone diagnostic and the benchmark's
    dominant-kernel column. Results retain refused rows in census order; fatal failures propagate
    (the benchmark caller catches them to preserve its already-paid-for result line).

    [stop], asked before each kernel, ends the loop there: the rows returned are then the kernels
    timed before it said so, fewer than the census. [time_kernel ~i timing] runs kernel [i]'s
    compile-and-time [timing] (default: just runs it) -- the seam a test stands a slow kernel in.
    [calls] is {!time_hermetic}'s. [hermetic ~i ~bind compile] compiles and times kernel [i]
    (default {!time_hermetic}), returning the mode its time was measured under beside the time;
    {!dominant_kernel}'s screen stands its one-reading timing in it. *)
let time_shipped_kernels ?out ?calls ?(stop = fun () -> false)
    ?(time_kernel = fun ~i:_ timing -> timing ())
    ?(volatility_of = fun ~i:_ (r : Context.routine) -> r.Context.volatility) ?hermetic ~ctx
    ~bindings routines =
  let calls = kernel_calls calls in
  let hermetic =
    match hermetic with
    | Some hermetic -> hermetic
    | None -> fun ~i:_ ~bind compile -> time_hermetic ~calls ~bind compile
  in
  let kernels = shipped_kernels routines in
  let n = List.length kernels in
  let rec attempted i = function
    | [] -> []
    | _ when stop () -> []
    | k :: rest ->
        let row = time_one i k in
        row :: attempted (i + 1) rest
  and time_one i (shipped, seg) =
    let bind, compile = compile_shipped_kernel ~ctx ~bindings ~i shipped seg in
    let result = time_kernel ~i (fun () -> hermetic ~i ~bind compile) in
    let row_out =
      match (out, result) with
      | Some out, _ -> Some out
      | None, Error _ -> Some Stdio.stderr
      | None, Ok _ -> None
    in
    Option.iter row_out ~f:(fun out ->
        let ws =
          String.concat ~sep:" "
            (List.map (writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
                 Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn)))
        in
        (match result with
        | Error failure ->
            Stdio.Out_channel.fprintf out "bench: kernel %d/%d %s %s (%s) w: %s\n" i n
              (segment_geometry seg) (hermetic_failure_label failure)
              (hermetic_failure_detail failure) ws
        | Ok (_timing, spread, routine) ->
            Stdio.Out_channel.fprintf out "bench: kernel %d/%d %s %s %s mma:%s vol:%s w: %s\n" i n
              (kernel_time_fields spread) (segment_geometry seg) (segment_io seg)
              (Ir.C_syntax.mma_summary_string routine.Context.mma)
              (volatility_field (volatility_of ~i routine))
              ws);
        Stdio.Out_channel.flush out);
    (i, seg, result)
  in
  attempted 0 kernels

(** Full-step controls precede this: isolated backward/SGD mutates gradients/weights. Each kernel is
    timed alone ({!time_hermetic}), so the sum of their medians is not step latency. *)
let time_shipped_segments ?(out = Stdio.stdout) ?calls ~ctx ~bindings routines =
  let calls = kernel_calls calls in
  Stdio.Out_channel.fprintf out "segment times (%s; each kernel alone):\n"
    (kernel_timing_legend ~backend:(Context.backend_name ctx) ~calls
       (Bench_retime.configured_timing ()));
  let outcomes =
    time_shipped_kernels ~out ~calls ~ctx ~bindings routines
    |> List.map ~f:(fun (_, _, result) -> Result.map result ~f:(fun (_, spread, _) -> spread))
  in
  let timed = List.filter_map outcomes ~f:Result.ok in
  Stdio.Out_channel.fprintf out
    "  total (sum of per-segment medians, not step latency): %.4f ms (%d/%d timed)\n"
    (List.sum (module Float) timed ~f:(fun s -> s.Bench_retime.ms))
    (List.length timed) (List.length outcomes);
  Stdio.Out_channel.flush out;
  outcomes

(** Whether every node the kernel touches is 16-bit float storage computed at 16 bits — the
    [f16-native] ceiling's case (gh-ocannl-575), which only a target with native 16-bit arithmetic
    has: the same [Numerics.cpu_compute_prec] resolution the emitter uses. *)
let narrow_native ~(limits : Ir.Backend_intf.hardware_limits) (s : Ir.Cost_model.summary) =
  let is_half = function Ir.Ops.Half_prec _ -> true | _ -> false in
  limits.Ir.Backend_intf.native_fp16_arithmetic
  && (not (List.is_empty s.Ir.Cost_model.per_node))
  && List.for_all s.Ir.Cost_model.per_node ~f:(fun (tn, _) ->
      is_half (Lazy.force tn.Tn.storage_prec))
  && is_half (Ir.Numerics.cpu_compute_prec ~native_fp16_arithmetic:true Ir.Ops.half)

(** Resolves a GPU tensorized kernel's matrix-unit compute ceiling from the intrinsic [Tile_mma]
    formats and emitted accumulator precisions recorded during its compile (gh-ocannl-1092). Fails
    closed to {!Bench_json.Mma_no_peak} when the kernel is partially tensorized
    ([scalar_fallbacks > 0]), no emitted format is recorded, an operand pair is unresolved or mixed,
    a kernel mixes distinct MMA formats or accumulators, an advisory peak does not match the emitted
    accumulator width, or a config override is invalid/non-finite. *)
let mma_ceiling_of ~backend ~(limits : Ir.Backend_intf.hardware_limits)
    (mma : Ir.C_syntax.mma_summary) : Bench_json.mma_ceiling =
  let module BI = Ir.Backend_intf in
  if mma.Ir.C_syntax.scalar_fallbacks > 0 then
    Bench_json.Mma_no_peak
      (Printf.sprintf
         "tensor-core kernel: partially tensorized (%d scalar fallback(s)): mixed matrix-unit and \
          scalar contractions have no single ceiling"
         mma.Ir.C_syntax.scalar_fallbacks)
  else
    match limits.BI.mma with
    | None ->
        Bench_json.Mma_no_peak
          (Printf.sprintf "tensor-core kernel: backend %s advertises no mma capability" backend)
    | Some mma_cap -> (
        match mma.Ir.C_syntax.emitted_formats with
        | [] -> Bench_json.Mma_no_peak "tensor-core kernel: no emitted MMA format recorded"
        | emitted -> (
            let resolve (e : Ir.C_syntax.emitted_mma) =
              match
                BI.mma_format_triple_for_precisions ~tf32_matmuls:e.mma_tf32 mma_cap
                  ~a_prec:e.mma_a_prec ~b_prec:e.mma_b_prec ~d_prec:e.mma_d_prec
              with
              | Some (a_fmt, b_fmt, _) when BI.equal_mma_input_format a_fmt b_fmt ->
                  Ok (a_fmt, e.mma_accum_prec)
              | Some (a_fmt, b_fmt, _) ->
                  Error
                    (Printf.sprintf "mixed operand formats (%s x %s)"
                       (BI.mma_input_format_name a_fmt) (BI.mma_input_format_name b_fmt))
              | None ->
                  Error
                    (Printf.sprintf "unrecognized MMA triple (%s x %s -> %s)"
                       (Ir.Ops.prec_string e.mma_a_prec) (Ir.Ops.prec_string e.mma_b_prec)
                       (Ir.Ops.prec_string e.mma_d_prec))
            in
            let resolved = List.map emitted ~f:resolve in
            match List.find_map resolved ~f:Result.error with
            | Some problem ->
                Bench_json.Mma_no_peak (Printf.sprintf "tensor-core kernel: %s" problem)
            | None -> (
                let equal_pair (f1, a1) (f2, a2) =
                  BI.equal_mma_input_format f1 f2 && Ir.Ops.equal_prec a1 a2
                in
                let distinct =
                  List.fold resolved ~init:[] ~f:(fun acc r ->
                      let pair = Result.ok_or_failwith r in
                      if List.mem acc pair ~equal:equal_pair then acc else pair :: acc)
                  |> List.rev
                in
                match distinct with
                | [ (fmt, accum_prec) ] -> (
                    let fmt_name = BI.mma_input_format_name fmt in
                    let source_string = function
                      | Autotune.Mma_peak_config key -> Printf.sprintf "%s config" key
                      | Autotune.Mma_peak_backend prov ->
                          Printf.sprintf "%s %s" backend (BI.mma_peak_provenance_string prov)
                      | Autotune.Mma_peak_scalar_alu `Backend ->
                          Printf.sprintf "%s class constant (mma shares shader ALU)" backend
                      | Autotune.Mma_peak_scalar_alu `Config ->
                          "model_peak_flops config (mma shares shader ALU)"
                    in
                    match Autotune.mma_peak_leg ~limits ~accum_prec fmt with
                    | Autotune.Mma_peak_found (flops, src) ->
                        Bench_json.Mma_peak { format = fmt_name; flops; source = source_string src }
                    | Autotune.Mma_peak_unavailable reason ->
                        Bench_json.Mma_no_peak (Printf.sprintf "tensor-core kernel: %s" reason))
                | many ->
                    let names =
                      String.concat ~sep:", "
                        (List.map many ~f:(fun (f, a) ->
                             Printf.sprintf "%s->%s" (BI.mma_input_format_name f)
                               (Ir.Ops.prec_string a)))
                    in
                    Bench_json.Mma_no_peak
                      (Printf.sprintf "tensor-core kernel mixes MMA formats (%s): no single ceiling"
                         names))))

(** How many written nodes a kernel's label names before eliding the rest. *)
let label_writes = 3

(** The dominant kernel's {!Bench_json.kernel} record for shipped segment [seg], with what was
    measured of it, and its whole-kernel {!Ir.Cost_model.analyze} summary (the ceiling's
    [narrow_native] reads every node it touches, staging included). The op counts are the whole
    kernel's; [bytes] and [bytes_exact] are global memory's only ({!global_counts}, gh-ocannl-1520),
    the traffic the bandwidth ceiling it is scored against moves -- the same count as the kernel
    table's [io:] field. *)
let dominant_kernel_record ~segment ~segments ~declined ~seg_ms ?(seg_ms_lo = Float.nan)
    ?(seg_ms_hi = Float.nan) ~timing ~segments_ms ~tensorization seg =
  let module CM = Ir.Cost_model in
  let s = CM.analyze seg.Ir.Low_level.llc in
  let g = global_counts seg s in
  let written_tensors = written_tensor_names seg in
  let written_tensor_ids = written_tensor_ids seg in
  let launch_geometry = segment_launch_geometry seg in
  let writes =
    let names =
      List.map (writes_of seg.Ir.Low_level.llc) ~f:(fun tn ->
          Stdlib.Format.asprintf "%a" Tn.Debug_name.pp (Tn.debug_name tn))
    in
    let shown = List.take names label_writes in
    String.concat ~sep:" " shown
    ^
    if List.length names > label_writes then Printf.sprintf " +%d" (List.length names - label_writes)
    else ""
  in
  ( {
      Bench_json.segment;
      segments;
      declined;
      writes;
      written_tensors;
      written_tensor_ids;
      launch_geometry;
      seg_ms;
      seg_ms_lo;
      seg_ms_hi;
      timing = Autotune.timing_string timing;
      segments_ms;
      tensorization;
      flops = s.CM.flops;
      bytes = CM.total_bytes g;
      flops_exact = not s.CM.flops_approx;
      bytes_exact = not (CM.footprint_approximate g);
      opaque = s.CM.opaque;
    },
    s )

(** Times every kernel of [routines] — the compiled routines of one step — and returns the
    {!Bench_json.dominant_kernel_object} of the slowest. [ctx] is the context the step last ran in
    and [bindings] the ones the step was compiled with; call after the timed steps, since timing a
    kernel alone mutates its outputs. Never raises: the instrument runs after the whole measurement
    has been paid for, and a cell must not lose its result line to a diagnostic column, so any
    failure is reported on stderr and as a ["no-kernel"] verdict naming it.

    Screen, then re-time (gh-ocannl-1763), the screen in two stages (gh-ocannl-1818). Each kernel is
    compiled on its own, run once and SCREENED with one timing call under
    {!Bench_retime.screen_timing} ([isolated]: no batch-depth calibration, which cost over a second
    a call on CUDA/HIP); the {!Bench_retime.screen_wide_at_most} slowest readings, plus any kernel
    with no reading, stay compiled ({!Bench_retime.screen_keep_wide}, the rest released as the
    screen goes). Once every kernel is screened, those are RE-SCREENED with one call each under the
    configured [autotune_timing] ({!Bench_retime.rescreen}), which keeps the candidates -- within
    {!Bench_retime.screen_ratio} of the slowest admitted re-screened reading, at most
    {!Bench_retime.screen_at_most}, plus any with no reading -- and releases the rest; the
    candidates are re-timed together in one {!Bench_retime.retime} session of [calls] (default
    {!kernel_calls}) calls each, interleaved, and released. Both screens rank a reading the
    admission gate refused by its minimum ({!Bench_retime.screen_reading}), and the closing line
    counts them per stage. Dominance is by median among the candidates, and the record carries the
    dominant kernel's range beside it, as when every kernel was re-timed (gh-ocannl-1694): what the
    screen removes is the [calls] calls on each of the many kernels nowhere near the slowest, which
    cost the instrument about 2.1 s a kernel on a 178-kernel Metal step. A kernel's time in
    [segments_ms] is, for a candidate, its re-timed median; for a re-screened kernel, its
    configured-objective reading; for the rest, its one isolated reading. With the table on
    ({!kernel_table_enabled}) every kernel is instead re-timed on its own, as before, so every row
    states a median and range. A closing stderr line states the three stages' wall times, the
    dominant kernel's rank among the re-screened kernels' isolated readings (how close the first
    stage came to leaving it out) and, with two candidates timed, the dominant kernel's paired ratio
    over the runner-up ({!Bench_retime.paired_ratio}).

    Nor may it eat the cell: past [budget_s] seconds (default {!dominant_kernel_budget_s}) it stops
    and reports ["no-kernel"], instrument over budget (gh-ocannl-1260). It is stopped mid-kernel
    where {!instrument_preemptible} ({!with_deadline}), and in any case starts no kernel, no
    re-screen reading and no re-timing once the budget has passed. A kernel that started inside the
    budget and is not interrupted (Windows, or a long foreign call) may finish past it; when that
    was the last stage, every kernel was timed and the column is the full answer, so it is reported
    -- the budget bounds the instrument's cost, and discarding a completed measurement would recover
    none of it. [calls] is {!time_shipped_kernels}'; [time_kernel ~i] wraps kernel [i]'s compile and
    screen (its compile and full timing with the table on), once per kernel in launch order.

    Two kernels whose ranges overlap are not resolved apart, so on a step whose two slowest kernels
    are that close, which one is named can change between processes. *)
let dominant_kernel ?calls ?budget_s ?(time_kernel = fun ~i:_ timing -> timing ())
    ?(volatility_of = fun ~i:_ (r : Context.routine) -> r.Context.volatility) ~ctx ~bindings
    routines =
  let calls = kernel_calls calls in
  let budget_s = Option.value_or_thunk budget_s ~default:dominant_kernel_budget_s in
  let clock = Mtime_clock.counter () in
  let elapsed_s () = Mtime.Span.to_float_ns (Mtime_clock.count clock) /. 1e9 in
  let over_budget () = Float.(elapsed_s () > budget_s) in
  let started = ref 0 in
  let time_kernel ~i timing =
    started := i + 1;
    time_kernel ~i timing
  in
  let limits = Context.hardware_limits ctx in
  let backend = Context.backend_name ctx in
  let gpu = Ir.Backend_intf.binds_hardware_grid (Context.backend_facts_of_name backend) in
  let flops_leg, bandwidth_leg = Autotune.envelope_legs ~limits in
  let leg_source key = function
    | v, `Backend -> (v, Printf.sprintf "%s class constant" backend)
    | v, `Config -> (v, Printf.sprintf "%s config" key)
  in
  let peak_flops = Option.map flops_leg ~f:(leg_source "model_peak_flops") in
  let peak_memory_bandwidth =
    Option.map bandwidth_leg ~f:(leg_source "model_peak_memory_bandwidth")
  in
  let kernels = shipped_kernels routines in
  let n = List.length kernels in
  let no_kernel ?kernels note =
    Stdio.eprintf "bench: dominant kernel: %s\n%!" note;
    Bench_json.dominant_kernel_object ~note ?kernels ~ceiling:(Error note) None
  in
  (* The screen's candidates: kernel index, its compiled context and routine, its screen reading.
     Held compiled until the re-timing, and released on every path out of the instrument. *)
  let held = ref [] in
  (* Screen readings the admission gate refused, per stage: ranked by their minimum all the same
     ({!Bench_retime.screen_reading}), counted for the closing line, and tracked by segment ordinal
     so refused screening minimums are flagged [admitted: false] and excluded from timing deltas
     (gh-ocannl-2538). *)
  let refused_screen = ref 0 and refused_rescreen = ref 0 in
  let refused_screen_ids = Hash_set.create (module Int)
  and refused_rescreen_ids = Hash_set.create (module Int) in
  let retiming = ref None in
  let over_budget_note () =
    Printf.sprintf
      "instrument over budget: stopped after %.1f s with %d of %d kernels started%s, past its %g s \
       budget (BENCH_DOMINANT_KERNEL_BUDGET_S)"
      (elapsed_s ()) !started n
      (match !retiming with
      | None -> ""
      | Some (`Rescreen kernels) -> Printf.sprintf " and %d kernels being re-screened" kernels
      | Some (`Retime candidates) -> Printf.sprintf " and %d candidates being re-timed" candidates)
      budget_s
  in
  let release_held () =
    (* Every held context is attempted, each dropped from [held] only once released, and a failure
       (an asynchronous device error surfacing at the release's synchronization) is contained: the
       first one is returned, for the instrument to report as it reports a failure of its own,
       rather than escaping the cell. [Context.release] is idempotent, so a context an interrupted
       release left in [held] is safely released again. *)
    List.fold !held ~init:None ~f:(fun first (j, kctx, _, _) ->
        match Context.release kctx with
        | () ->
            held := List.filter !held ~f:(fun (k, _, _, _) -> k <> j);
            first
        | exception exn -> Option.first_some first (Some exn))
  in
  let screen ~i ~bind compile =
    with_hermetic ~bind compile ~f:(fun kctx routine ~run_once ->
        (* Held before anything else can raise, so the instrument's exit releases it. *)
        held := (i, kctx, routine, None) :: !held;
        run_once ();
        let reading, refused =
          Bench_retime.read_screen ~timing:Bench_retime.screen_timing (kctx, routine)
        in
        if refused then (
          Int.incr refused_screen;
          Hash_set.add refused_screen_ids i);
        held :=
          List.map !held ~f:(fun ((k, c, r, _) as e) -> if k = i then (k, c, r, reading) else e);
        let _kept, dropped =
          Bench_retime.screen_keep_wide (List.map !held ~f:(fun ((_, _, _, r) as e) -> (e, r)))
        in
        List.iter dropped ~f:(fun (j, kctx, _, _) ->
            Context.release kctx;
            held := List.filter !held ~f:(fun (k, _, _, _) -> k <> j));
        Ok (Bench_retime.screen_timing, Bench_retime.spread_of [| reading |], routine))
  in
  let table = kernel_table_enabled () in
  if table then
    Stdio.eprintf "bench: per-kernel table (%s; each kernel alone)\n%!"
      (kernel_timing_legend ~backend ~calls (Bench_retime.configured_timing ()));
  let rows_of rows =
    if table then
      Stdio.eprintf "bench: per-kernel table: %d of %d kernels timed in %.1f s\n%!"
        (List.count rows ~f:(fun (_, _, result) -> Result.is_ok result))
        n (elapsed_s ());
    rows
  in
  (* Each row's time and whether it decides dominance: with the table on every timed kernel was
     re-timed; otherwise the candidates are, and the rest keep their screen reading. *)
  let measure () =
    let rows =
      rows_of
        (time_shipped_kernels
           ?out:(if table then Some Stdio.stderr else None)
           ?hermetic:(if table then None else Some screen)
           ~calls ~stop:over_budget ~time_kernel ~volatility_of ~ctx ~bindings routines)
    in
    if table || List.length rows < n then (rows, `Retimed_all, [], [])
    else if over_budget () then raise Instrument_over_budget
    else
      let screen_s = elapsed_s () in
      (* The second stage (gh-ocannl-1818): the first stage's kept kernels, read once each under the
         configured objective; what it drops is released before the re-timing. *)
      let wide = List.sort !held ~compare:(fun (a, _, _, _) (b, _, _, _) -> Int.compare a b) in
      retiming := Some (`Rescreen (List.length wide));
      let timing = Bench_retime.configured_timing () in
      let kept, dropped =
        Bench_retime.rescreen wide ~read:(fun (i, kctx, r, _) ->
            if over_budget () then raise Instrument_over_budget;
            let ((_, refused) as reading) = Bench_retime.read_screen ~timing (kctx, r) in
            if refused then (
              Int.incr refused_rescreen;
              Hash_set.add refused_rescreen_ids i);
            reading)
      in
      List.iter dropped ~f:(fun ((j, kctx, _, _), _) ->
          Context.release kctx;
          held := List.filter !held ~f:(fun (k, _, _, _) -> k <> j));
      let rescreen_s = elapsed_s () -. screen_s in
      let rescreened =
        List.map (kept @ dropped) ~f:(fun ((i, _, _, isolated), queued) -> (i, (isolated, queued)))
      in
      if over_budget () then raise Instrument_over_budget;
      let candidates = List.map kept ~f:fst in
      retiming := Some (`Retime (List.length candidates));
      let retimed_under, readings =
        if List.is_empty candidates then (timing, [])
        else Bench_retime.retime ~calls (List.map candidates ~f:(fun (_, kctx, r, _) -> (kctx, r)))
      in
      let retimed =
        List.map2_exn candidates readings ~f:(fun (i, _, _, _) rs -> (i, (retimed_under, rs)))
      in
      ( rows,
        `Screened (screen_s, rescreen_s, elapsed_s () -. screen_s -. rescreen_s, timing),
        rescreened,
        retimed )
  in
  let outcome =
    match with_deadline ~seconds:budget_s measure with
    | measured -> Ok measured
    | exception exn -> Error exn
  in
  let outcome =
    match (release_held (), outcome) with Some exn, Ok _ -> Error exn | _, outcome -> outcome
  in
  match outcome with
  | Error Instrument_over_budget -> no_kernel (over_budget_note ())
  | Error exn -> no_kernel ("instrument failed: " ^ Exn.to_string exn)
  | Ok (rows, _, _, _) when List.length rows < n -> no_kernel (over_budget_note ())
  | Ok (rows, how, rescreened, retimed) -> (
      (* Resolve each shipped kernel's reading ONCE into [(i, seg, outcome)] so the dominant-kernel
         summary and its JSON census row always report the exact same stage, timing mode, admission
         and spread (gh-ocannl-1860, gh-ocannl-2538). With the table on every timed kernel was
         re-timed in a session of its own ([`Alone timing]); otherwise re-timed candidates carry
         [`Candidate (timing, readings)], and the rest keep their second-stage re-screen reading
         when present else their first-stage isolated screen reading ([`Screen timing]). A candidate
         none of whose re-timed readings was admitted has no time ([`Untimed]). *)
      let resolved =
        List.map rows ~f:(fun (i, seg, result) ->
            let outcome =
              match result with
              | Error (Declined _) -> `Declined
              | Error (Untimed _) -> `Untimed
              | Ok (hermetic_timing, spread, routine) -> (
                  let mma = routine.Context.mma in
                  let timed_if_finite ~stage ~admitted ~timing ~deciding s =
                    if Float.is_finite s.Bench_retime.ms then
                      `Timed (s, mma, timing, stage, admitted, deciding)
                    else `Untimed
                  in
                  match how with
                  | `Retimed_all ->
                      timed_if_finite ~stage:"retimed" ~admitted:true ~timing:hermetic_timing
                        ~deciding:(`Alone hermetic_timing) spread
                  | `Screened (_, _, _, rescreen_timing) -> (
                      match List.Assoc.find retimed i ~equal:Int.equal with
                      | Some (retimed_under, rs) ->
                          let s = Bench_retime.spread_of rs in
                          if s.Bench_retime.admitted = 0 then `Untimed
                          else
                            timed_if_finite ~stage:"retimed" ~admitted:true ~timing:retimed_under
                              ~deciding:(`Candidate (retimed_under, rs))
                              s
                      | None -> (
                          match List.Assoc.find rescreened i ~equal:Int.equal with
                          | Some (_, (Some _ as queued)) ->
                              timed_if_finite ~stage:"rescreened"
                                ~admitted:(not (Hash_set.mem refused_rescreen_ids i))
                                ~timing:rescreen_timing ~deciding:(`Screen rescreen_timing)
                                (Bench_retime.spread_of [| queued |])
                          | Some (_, None) | None ->
                              timed_if_finite ~stage:"screened"
                                ~admitted:(not (Hash_set.mem refused_screen_ids i))
                                ~timing:hermetic_timing ~deciding:(`Screen hermetic_timing) spread))
                  )
            in
            (i, seg, outcome))
      in
      let timed =
        List.filter_map resolved ~f:(function
          | i, seg, `Timed (s, mma, _, _, _, deciding) -> Some (i, seg, s, mma, deciding)
          | _, _, (`Declined | `Untimed) -> None)
      in
      let median (_, _, s, _, _) = s.Bench_retime.ms in
      let by_median a b = Float.compare (median a) (median b) in
      let deciding =
        List.filter timed ~f:(fun (_, _, _, _, how) ->
            match how with `Alone _ | `Candidate _ -> true | `Screen _ -> false)
      in
      (* The one selection both the closing line and the record name, ties to the earlier kernel. *)
      let dominant = List.max_elt deciding ~compare:by_median in
      (match how with
      | `Retimed_all -> ()
      | `Screened (screen_s, rescreen_s, retime_s, rescreen_timing) ->
          let runner_up =
            match dominant with
            | Some (i, _, _, _, `Candidate (_, num)) -> (
                match
                  List.max_elt
                    (List.filter deciding ~f:(fun (j, _, _, _, _) -> j <> i))
                    ~compare:by_median
                with
                | Some (j, _, _, _, `Candidate (_, den)) ->
                    Printf.sprintf "; k%d over k%d: %s" i j
                      (Bench_retime.ratio_fields ~name:"ratio"
                         (Bench_retime.paired_ratio ~num ~den))
                | _ -> "")
            | _ -> ""
          in
          (* How close the first stage came to leaving the dominant kernel out: its rank among the
             re-screened kernels' isolated readings, the margin {!Bench_retime.screen_wide_at_most}
             is there for. *)
          let isolated_rank =
            match dominant with
            | None -> ""
            | Some (d, _, _, _, _) -> (
                let isolated = List.filter_map rescreened ~f:(fun (_, (isolated, _)) -> isolated) in
                match List.Assoc.find rescreened d ~equal:Int.equal with
                | Some (Some r, _) ->
                    Printf.sprintf "; k%d's isolated reading ranked %d of %d" d
                      (Bench_retime.rank_among r isolated)
                      (List.length isolated)
                | Some (None, _) -> Printf.sprintf "; k%d had no isolated reading" d
                | None -> "")
          in
          Stdio.eprintf
            "bench: dominant kernel: screened %d kernels with one %s timing call each in %.1f s \
             (%d refused, ranked by their minimum), re-screened the %d slowest (at most %d) with \
             one %s call each in %.1f s (%d refused), re-timed %d candidates (within %gx of the \
             slowest admitted re-screened reading, at most %d) with %d calls each in %.1f s%s%s\n\
             %!"
            n
            (Autotune.timing_string Bench_retime.screen_timing)
            screen_s !refused_screen (List.length rescreened) Bench_retime.screen_wide_at_most
            (Autotune.timing_string rescreen_timing)
            rescreen_s !refused_rescreen (List.length retimed) Bench_retime.screen_ratio
            Bench_retime.screen_at_most calls retime_s isolated_rank runner_up);
      let step_ambiguous = ambiguous_tensor_names kernels in
      let isolated_kernels =
        List.map resolved ~f:(fun (i, seg, outcome) ->
            let written_tensors = written_tensor_names seg in
            let written_tensor_ids = written_tensor_ids seg in
            let scratch_tensors = scratch_tensor_names seg in
            let ambiguous_tensors =
              dedup_preserve_order (List.filter written_tensors ~f:(Hash_set.mem step_ambiguous))
            in
            let launch_geometry = segment_launch_geometry seg in
            let untimed stage =
              {
                Bench_json.segment = i;
                written_tensors;
                written_tensor_ids;
                scratch_tensors;
                ambiguous_tensors;
                launch_geometry;
                seg_ms = Float.nan;
                seg_ms_lo = Float.nan;
                seg_ms_hi = Float.nan;
                timing = None;
                stage;
                admitted = false;
              }
            in
            match outcome with
            | `Declined -> untimed "declined"
            | `Untimed -> untimed "untimed"
            | `Timed (s, _, timing, stage, admitted, _) ->
                {
                  Bench_json.segment = i;
                  written_tensors;
                  written_tensor_ids;
                  scratch_tensors;
                  ambiguous_tensors;
                  launch_geometry;
                  seg_ms = s.Bench_retime.ms;
                  seg_ms_lo = s.Bench_retime.lo_ms;
                  seg_ms_hi = s.Bench_retime.hi_ms;
                  timing = Some (Autotune.timing_string timing);
                  stage;
                  admitted;
                })
      in
      match dominant with
      | None when n = 0 -> no_kernel ~kernels:[] "the step shipped no kernel segments"
      | None when not (List.is_empty timed) ->
          no_kernel ~kernels:isolated_kernels
            (Printf.sprintf
               "none of the %d candidates re-timed had a timing call admitted, though %d of the %d \
                kernels were screened"
               (List.length retimed) (List.length timed) n)
      | None ->
          let untimed =
            List.count rows ~f:(fun (i, _, r) ->
                match r with
                | Error (Untimed _) -> true
                | Error (Declined _) -> false
                | Ok _ -> List.Assoc.mem retimed i ~equal:Int.equal)
          in
          no_kernel ~kernels:isolated_kernels
            (Printf.sprintf
               "none of the %d kernels was timed on its own: %d declined to compile alone, %d had \
                no timing call admitted"
               n (n - untimed) untimed)
      | Some (i, seg, spread, mma, how) ->
          let segments_ms = List.sum (module Float) timed ~f:median in
          let tensorization = Ir.C_syntax.tensorization_name mma.Ir.C_syntax.tensorization in
          let timing = match how with `Alone t | `Candidate (t, _) | `Screen t -> t in
          let kernel, s =
            dominant_kernel_record ~segment:i ~segments:n
              ~declined:(n - List.length timed)
              ~seg_ms:spread.Bench_retime.ms ~seg_ms_lo:spread.lo_ms ~seg_ms_hi:spread.hi_ms ~timing
              ~segments_ms ~tensorization seg
          in
          let mma_ceiling =
            if gpu && String.equal tensorization "tensorized" then
              Some (mma_ceiling_of ~backend ~limits mma)
            else None
          in
          let ceiling =
            Bench_json.choose_ceiling ~mma_ceiling ~gpu ~tensorization
              ~narrow_native:(narrow_native ~limits s) ~peak_flops ~peak_memory_bandwidth
          in
          Bench_json.dominant_kernel_object ~kernels:isolated_kernels ~ceiling (Some kernel))

(** The compiled routines of a step shape, for {!dominant_kernel}. *)
let step_routines = function
  | Plain routine | Device_gate (_, _, routine, _) -> [ routine ]
  | Host_gate (_, _, grad_routine, sgd_routine) ->
      (* The host gate skips the optimizer on a non-finite checksum: if no timed step launched it,
         its kernels are not part of the measured step and cannot be its dominant kernel. *)
      if !host_gated_optimizer_runs > !optimizer_runs_at_window then [ grad_routine; sgd_routine ]
      else [ grad_routine ]

(** {1 The measurement protocol's parameters, apart from the fixture (gh-ocannl-702)}

    [benchmarks/fixtures/] holds only [DIGESTS.txt] in a fresh checkout: the [.safetensors] files
    are generated by [gen_fixtures.py], which needs a provisioned Python ML environment. So for as
    long as {!measure_and_emit} read its step counts off a [Safetensors.t] directly, nothing in a
    checkout could run it at all — the seam every benchmark number in every report passes through
    was guarded by the type checker agreeing that eleven labelled arguments have the right types,
    and by unit tests of [Bench_json.result_line] fed fabricated values. Naming the four values the
    protocol actually reads is what lets {!run_self_test} drive the whole of it on a model
    fabricated in memory, with no file on disk and no Python. *)

(** What an OCANNL cell's result line calls its memory counter (gh-ocannl-1006): the short tag the
    report prints on the row, and the long description its legend expands that tag into.

    Named on the wire rather than left to the [framework] column because the counters the report
    puts side by side are not one quantity: this one and [torch.cuda.max_memory_allocated] are both
    an allocator's high-water mark in requested bytes, while a current gauge sampled at step
    boundaries is a lower bound on the same window. What it covers is {!Ir.Alloc_census}'s coverage
    -- the pools recorded at the shared allocator seam -- which excludes a device's reserved
    merge-buffer slab, the loaded code modules and the host-side arrays. The tag says [all backends]
    because that coverage is backend-independent: a [cc] pool is counted exactly as a CUDA one. *)
let peak_memory_counter = "ocannl-seam"

let peak_memory_source = "OCANNL allocator seam high-water (requested bytes, all backends)"

type protocol = {
  workload : string;  (** The result line's [workload] field: the fixture's [name] metadata. *)
  parity_steps : int;  (** Steps whose losses are reported one by one, as the parity checksum. *)
  warmup_steps : int;  (** Untimed steps between the parity window and the timed one. *)
  timed_steps : int;  (** Steps timed twice over: per-step synced, then queued. *)
  fixture : (string * int) option;
      (** The fixture's path and size in bytes, for the checkpoints' identity (gh-ocannl-1209);
          [None] for a model fabricated in memory. *)
}

(** [fixture] is the path [st] was read from. *)
let protocol_of_st ~fixture st =
  {
    workload = get_meta st "name";
    parity_steps = meta_int st "parity_steps";
    warmup_steps = meta_int st "warmup_steps";
    timed_steps = meta_int st "timed_steps";
    fixture = Some (fixture, (Unix.stat fixture).Unix.st_size);
  }

(** Runs the measurement protocol and emits the JSON result line, which it also returns. [run_step]
    advances the batch binding and enqueues one step; [read_loss] returns the current loss value
    (awaits the device); [sync] awaits all queued work. [out] is where the line is written —
    [stdout], where [orchestrate.py] reads a cell's result, except for {!run_self_test}, which
    redirects it so that a golden carries no timings.

    Keep the protocol here rather than in a caller (gh-ocannl-702): {!run_self_test} is what stands
    behind this function in a fresh checkout, and it stands behind exactly what this function does.

    [storage_of] is the model body's output, whose compiled storage precision the line reports as
    [storage_precision] beside the requested [precision] ({!storage_precision}).

    [dominant_kernel] measures the report's %-of-peak column (see {!dominant_kernel}); it is called
    once, after the timed steps and the memory reading, unless [BENCH_DOMINANT_KERNEL=0]. Without it
    the line carries [null] there.

    Until the result line, the protocol writes {!Bench_json.checkpoint_line}s to [checkpoint_out]
    (default [stderr]), flushed, behind {!Bench_json.checkpoint_prefix} (gh-ocannl-1209): one after
    every parity step, and one after the timed steps, before the dominant-kernel instrument. A
    driver that kills the cell during a later stage — the instrument included — still finds the
    completed losses in the cell's log. A checkpoint carries no timing: only the result line is a
    benchmark result, and a cell that never emitted one is a failed cell whatever it checkpointed.

    Every number in the line goes through {!Bench_json}, so a non-finite one is [null] rather than
    OCaml's [nan] / [inf]: a training run that diverges is exactly the run whose loss trajectory the
    report needs, and a line that does not parse is a cell [orchestrate.py] drops as a broken runner
    after the whole measurement has been paid for (gh-ocannl-676).

    The line's [searched] field states whether {e this process} ran a schedule search
    (gh-ocannl-644). A tuned cell is measured by a two-pass protocol — pass 1 searches and populates
    [autotune_cache/], a fresh pass 2 replays the cached winner and provides the step times, because
    a searching process is measurably slower per launch (accumulated modules and buffers; measured
    at +10.3% on small CUDA kernels behind a 16 s search, and ~0 behind a cheap one or where a step
    is milliseconds rather than microseconds -- gh-ocannl-675). Both passes emit the same
    [framework]/[backend]/[variant]/[precision], so without this field a report can quote pass-1
    timings as protocol-compliant ones indefinitely, and nothing in the artifact contradicts it —
    which is what [report-gh612-hip.md] did for fifteen revisions. [searched] is [false] for an
    untuned cell too: it says no search ran in this process, which for a cell that tunes nothing is
    both true and the condition the protocol wants — as it is for a tuned cell under
    [autotune_search=false], which ships the untuned default having neither searched nor replayed
    (the [tune] object's [no_searches] is what tells that apart from a replay — a count of arms
    whose {!Autotune.outcome} was one of the two states that search nothing, rather than an
    inference from two counters that are both zero). *)
let measure_and_emit ~routines ~protocol ~backend ~variant ?(precision = "f32") ?storage_of
    ~compile_s ?tokens_per_step ?tune ?(out = Stdio.stdout) ?(checkpoint_out = Stdio.stderr)
    ?dominant_kernel ~run_step ~read_loss ~sync () =
  let { workload; parity_steps; warmup_steps; timed_steps; fixture } = protocol in
  Stdio.eprintf "bench: compiled in %.1fs, starting %d parity steps\n%!" compile_s parity_steps;
  let dominant_kernel = if dominant_kernel_enabled () then dominant_kernel else None in
  (* Read now, so a malformed budget or call count fails the cell before it measures anything. *)
  if Option.is_some dominant_kernel then (
    ignore (dominant_kernel_budget_s () : float);
    ignore (kernel_calls None : int));
  let profile = Option.map Utils.active_profile ~f:(fun (_, name, _) -> name) in
  (* Resolved once, so every checkpoint and the result line carry the same record of the regime. *)
  let regime_knobs =
    List.map (Utils.profile_payload_sources "approximate") ~f:(fun (key, resolution) ->
        ( key,
          Option.map resolution ~f:(fun (value, source) ->
              (value, Utils.config_source_label source)) ))
  in
  (* The same record for every key the process inherited from its environment (gh-ocannl-1337): the
     observation the driver's [ambient_ocannl_shadowed] stamp is checked against. *)
  let ambient_resolved =
    List.map (Utils.inherited_env_key_sources ()) ~f:(fun (var, key, resolution) ->
        ( var,
          key,
          Option.map resolution ~f:(fun (value, source) ->
              (value, Utils.config_source_label source)) ))
  in
  let checkpoint ~completed_steps at losses =
    Stdio.Out_channel.output_string checkpoint_out
      (Bench_json.checkpoint_prefix
      ^ Bench_json.checkpoint_line ~backend ~variant ~precision ~profile ~regime_knobs
          ~ambient_resolved ~workload ~fixture ~executable:Stdlib.Sys.executable_name ~parity_steps
          ~dominant_kernel:(Option.is_some dominant_kernel) ~completed_steps ~at ~losses
      ^ "\n");
    (* Flushed at once: a kill does not unwind, so a checkpoint still in this process's buffer is
       one the driver never sees. *)
    Stdio.Out_channel.flush checkpoint_out
  in
  (* Monotonic high-resolution clock (not [Unix.gettimeofday]): on Windows the latter ticks at ~1
     ms, which floors sub-millisecond step times to 0. *)
  let elapsed_ms c0 = Mtime.Span.to_float_ns (Mtime_clock.count c0) /. 1e6 in
  let losses = Array.create ~len:parity_steps Float.nan in
  for i = 0 to parity_steps - 1 do
    let c0 = Mtime_clock.counter () in
    run_step ();
    let l = read_loss () in
    losses.(i) <- l;
    Stdio.eprintf "bench: parity step %d loss %.6g (%.2fs)\n%!" i l (elapsed_ms c0 /. 1000.);
    checkpoint ~completed_steps:(i + 1)
      (Bench_json.In_parity (i + 1))
      (Array.sub losses ~pos:0 ~len:(i + 1))
  done;
  for _ = 1 to warmup_steps do
    run_step ()
  done;
  sync ();
  (* The memory column's bracket (gh-ocannl-1006). Here, not at process exit: a tuned cell's search
     allocates a candidate buffer per arm, so a counter read at the end reports the SEARCH's high
     water rather than the workload's. Rebasing after the warmup makes the reading the workload's
     steady-state footprint -- everything still held at this point, plus anything the timed steps go
     on to allocate -- which is the quantity a footprint-scoped materialization trades time for. *)
  Ir.Alloc_census.reset_peak ();
  optimizer_runs_at_window := !host_gated_optimizer_runs;
  let synced =
    Array.init timed_steps ~f:(fun _ ->
        let c0 = Mtime_clock.counter () in
        run_step ();
        sync ();
        elapsed_ms c0)
  in
  let c0 = Mtime_clock.counter () in
  for _ = 1 to timed_steps do
    run_step ()
  done;
  sync ();
  let queued_ms = elapsed_ms c0 /. Float.of_int timed_steps in
  let peak_memory =
    Some
      ( (Ir.Alloc_census.snapshot ()).Ir.Alloc_census.peak_pool_bytes,
        peak_memory_counter,
        peak_memory_source )
  in
  (* The %-of-peak column's instrument (gh-ocannl-1006): after the timed steps AND after the memory
     reading, because it compiles one routine per kernel and runs each on its own -- which is
     neither the workload's step time nor its footprint, and mutates the kernels' outputs. It can
     also cost more than the workload, so the completed losses are checkpointed first. *)
  checkpoint
    ~completed_steps:(parity_steps + warmup_steps + (2 * timed_steps))
    Bench_json.Before_diagnostics losses;
  let dominant_kernel = Option.map dominant_kernel ~f:(fun measure -> measure ()) in
  Array.sort synced ~compare:Float.compare;
  let line =
    Bench_json.result_line ~backend ~variant ~precision
      ?storage_precision:(Option.map storage_of ~f:storage_precision)
      ~profile ~regime_knobs ~ambient_resolved ~fp_licences:(fp_licence_record ()) ~workload
      ~compile_s
      ~searched:(Option.value_map tune ~default:false ~f:searched)
      ~shipped_mma:(mma_wire (step_census routines))
      ?tokens_per_step ?tune:(Option.bind tune ~f:tune_json) ~p10:(percentile synced 10.)
      ~p50:(percentile synced 50.) ~p90:(percentile synced 90.) ~queued_ms ~timed_steps ~peak_memory
      ?dominant_kernel ~losses ()
  in
  Stdio.Out_channel.output_string out (line ^ "\n");
  Stdio.Out_channel.flush out;
  line

(** {1 Fixture-free self-test of the measurement path (gh-ocannl-702)}

    [benchmarks/fixtures/] is empty in a fresh checkout and the runners are dispatched through
    [benchmarks/.venv], so without a provisioned Python ML environment no benchmark cell can be run
    at all — including the OCANNL ones, which need nothing from torch but the bytes. That left
    {!measure_and_emit} — the emitter every OCANNL benchmark cell's result flows through — with no
    executable guard anywhere: a break in it would first show up as a wrong number on a GPU box,
    days later.

    {!run_self_test} closes that with a run that needs no file on disk. It is deliberately {e not} a
    comparable measurement: its model is fabricated in this process, so its bytes are not the
    byte-identical fixture the cross-framework parity gate is built on, and its workload name says
    so. It sidesteps the fixture contract rather than weakening it. *)

(** The self-test's protocol. [selftest-tiny] is not a benchmark cell and its numbers compare to
    nothing — see above. The step counts keep the whole run to seconds on any backend while leaving
    [timed_steps] large enough that {!percentile} lands the three reported percentiles on three
    different samples: a swap of [~p10] and [~p90] then emits a line whose percentiles are out of
    order, and that argument mapping into [Bench_json.result_line] is the one link between the
    protocol and the wire format that no unit test of either half can reach. *)
let self_test_protocol =
  {
    workload = "selftest-tiny";
    parity_steps = 2;
    warmup_steps = 1;
    timed_steps = 5;
    fixture = None;
  }

(** The f32 leg, built rather than parsed. {!precision_leg} reads [BENCH_PRECISION] and friends from
    the environment, which is right for a runner and wrong here: the self-test's emitted record is
    diffed against a golden, so an ambient [BENCH_PRECISION] must not be able to change what it
    reports. *)
let self_test_leg =
  {
    label = "f32";
    base = "f32";
    prec = None;
    static_scale = false;
    gate_interval = None;
    init_scale = 65536.;
  }

(** Trains a tiny MLP over data fabricated in memory, through the same step machinery every runner
    uses ({!train_step_parts}, {!compile_train_step}, {!run_train_step}), drives the full
    measurement protocol, and returns the emitted result line. [out] is where the line is emitted
    (default [stdout], as for a real cell).

    Not a benchmark, and not comparable to one: see {!self_test_protocol}. The backend is chosen the
    usual OCANNL way, so the same call smoke-tests the measurement path on whatever backend the
    caller is configured for.

    [checkpoint_out] is {!measure_and_emit}'s. [late_probe], when given, runs in place of the
    dominant-kernel instrument — the protocol's last stage — and its result stands in for that
    column: it is how a test stands a stalled or killed diagnostic where the real one runs.
    [dominant_kernel_budget_s], [dominant_kernel_calls] and [time_kernel] are {!dominant_kernel}'s
    [budget_s], [calls] and [time_kernel], for the real instrument; [before_instrument] runs right
    before it, after every measured stage -- where a test arms what the instrument must meet on
    entry (a timer), so that how long compiling and the timed steps took on the box cannot decide
    the outcome. *)
let run_self_test ?(out = Stdio.stdout) ?checkpoint_out ?(leg = self_test_leg) ?late_probe
    ?dominant_kernel_budget_s ?dominant_kernel_calls ?time_kernel ?before_instrument
    ?inspect_compiled ?inspect_step () =
  let module TDSL = Operation.DSL_modules.TDSL in
  let module IDX = Train.IDX in
  let n_samples = 8 and n_features = 4 and n_hidden = 5 and n_classes = 3 in
  (* Deterministic and RNG-free: what the self-test asserts on is the SHAPE of the emitted record,
     and a model that varied per run would turn a divergence to nan into a flake rather than a
     failure. *)
  let wave k = Float.of_int ((k * 37 % 19) - 9) /. 10. in
  let nd debug dims f = Ir.Ndarray.init_array ~debug Ir.Ops.single ~dims ~padding:None ~f in
  let x_nd =
    nd "selftest_x" [| n_samples; n_features |] (fun i -> wave ((i.(0) * n_features) + i.(1)))
  in
  let y_nd =
    nd "selftest_y" [| n_samples; n_classes |] (fun i ->
        if i.(1) = i.(0) % n_classes then 1. else 0.)
  in
  let w_nd name ~dout ~din = nd name [| dout; din |] (fun i -> wave (3 + (i.(0) * din) + i.(1))) in
  let b_nd name ~dout = nd name [| dout |] (fun _ -> 0.) in
  let xs = TDSL.rebatch ~l:"xs" x_nd () in
  let ys = TDSL.rebatch ~l:"ys" y_nd () in
  let w1 =
    TDSL.wrap_param ~l:"w1" ~i:[ n_features ] ~o:[ n_hidden ]
      (w_nd "w1" ~dout:n_hidden ~din:n_features)
      ()
  in
  let b1 = TDSL.wrap_param ~l:"b1" ~o:[ n_hidden ] (b_nd "b1" ~dout:n_hidden) () in
  let w2 =
    TDSL.wrap_param ~l:"w2" ~i:[ n_hidden ] ~o:[ n_classes ]
      (w_nd "w2" ~dout:n_classes ~din:n_hidden)
      ()
  in
  let b2 = TDSL.wrap_param ~l:"b2" ~o:[ n_classes ] (b_nd "b2" ~dout:n_classes) () in
  let logits =
    let open TDSL.O in
    b2 + (w2 * relu (b1 + (w1 * xs)))
  in
  let%op loss =
    Nn_blocks.cross_entropy_loss ~spec:"...|v" ~normalize_by:!..n_samples () ~logits ~targets:ys
  in
  let learning_rate = TDSL.O.( !. ) 0.01 in
  let parts = train_step_parts ~leg ~learning_rate loss in
  let ctx = Context.auto () in
  let backend = Context.backend_name ctx in
  let bindings = IDX.empty in
  let ctx = Train.init_params ctx bindings loss in
  let t0 = Unix.gettimeofday () in
  let ctx, routines =
    compile_train_step ~tune:false
      ~tuned:(fun _ _ -> failwith "bench self-test: the self-test does not autotune")
      ctx bindings parts
  in
  let compile_s = Unix.gettimeofday () -. t0 in
  Option.iter inspect_compiled ~f:(fun inspect -> inspect loss routines);
  let ctx_ref = ref ctx in
  let step_count = ref 0 in
  let run_step () =
    run_train_step routines ctx_ref ~step:!step_count;
    Int.incr step_count
  in
  let open Operation.At in
  (* No [~tune]: an untuned cell, so the line's [searched] is false and it carries no [tune] object.
     What the self-test guards is the protocol and the emitter, not the search. *)
  let line =
    measure_and_emit ~routines ~protocol:self_test_protocol ~backend ~variant:"self-test" ~compile_s
      ~storage_of:logits ~out ?checkpoint_out
      ~dominant_kernel:
        (Option.value late_probe ~default:(fun () ->
             Option.iter before_instrument ~f:(fun f -> f ());
             dominant_kernel ?budget_s:dominant_kernel_budget_s ?calls:dominant_kernel_calls
               ?time_kernel ~ctx:!ctx_ref ~bindings (step_routines routines)))
      ~run_step
      ~read_loss:(fun () -> (!ctx_ref, loss).@[0])
      ~sync:(fun () -> Context.sync !ctx_ref)
      ()
  in
  Option.iter inspect_step ~f:(fun inspect ->
      inspect !ctx_ref bindings loss (step_routines routines));
  line

(** Diagnostic (gh-ocannl-1413): the product-site census of a lowered routine under the four GPU
    segmentations (the default's and the search's, each plain and [arity_cuts]) — per [`Normal]
    segment, its product accumulations (a serial nest assigning a cell from its own read and exactly
    two other reads), which of them is the segment's matmul site as the seeders see it
    ({!Autotune.detect_matmul_canonical}, marked [*]), which other one is a site in a segment of its
    own ([+]), and how many seeds the search's lists hold for the segment. A site is not a seed: a
    companion can refute every seed of its segment, so read the seed counts (and, for the untuned
    plan, [bench_gpt_diag]'s seeded-default line) before concluding a site is tiled. Prints the
    segments with several products or none that is a site. Not part of the benchmark protocol. *)
let print_site_census ~limits ~static_indices opt =
  let module LL = Ir.Low_level in
  let module Sched = Ir.Schedule in
  let rec nest (llc : LL.t) depth =
    match llc with
    | LL.For_loop { body; _ } -> (
        match
          List.filter (LL.flat_lines [ body ]) ~f:(function
            | LL.Noop | LL.Comment _ -> false
            | _ -> true)
        with
        | [ single ] -> nest single (depth + 1)
        | _ -> None)
    | LL.If { body; _ } -> nest body depth
    | LL.Set { tn; idcs; llsc; _ } -> (
        let has_dynamic = ref false in
        let gets =
          let open LL.Access_fold in
          let policy = { structural with local_scopes = Skip } in
          let scalar _ acc (sc : LL.scalar_t) =
            match sc with
            | LL.Get (t, i) -> Continue ((t, i) :: acc)
            | LL.Get_dynamic _ ->
                has_dynamic := true;
                Prune acc
            | _ -> Continue acc
          in
          fold_scalar ~policy ~hooks:{ (hooks ()) with scalar } ~init:[] llsc
        in
        if !has_dynamic then None
        else
          let self (t, i) = phys_equal t tn && Ir.Indexing.Index_vec.equal i idcs in
          match List.partition_tf gets ~f:self with
          | _ :: _, [ _; _ ] -> Some (tn, depth)
          | _ -> None)
    | _ -> None
  in
  let products (pre : LL.optimized) =
    List.filter_map (LL.flat_lines [ pre.LL.llc ]) ~f:(fun stmt ->
        Option.map (nest stmt 0) ~f:(fun (tn, depth) -> (stmt, tn, depth)))
  in
  let one ~label ~arity_cuts ~fold_zeros ~min_parallel =
    let preset seg = Ok (Sched.default_gpu ?min_parallel ~limits seg) in
    let zero_sched tns = Sched.zero_expansion ~limits tns in
    match
      Sched.fission_segmented ~promote_locals:true ~arity_cuts ~fold_zeros
        ?keep_mapping:(Sched.fission_keep_mapping ~is_gpu:true ~limits)
        ~preset ~zero_sched ~static_indices opt
    with
    | Error c ->
        Stdio.printf "site census [%s]: fission refused (%s)\n" label
          (Ir.Schedule_outcome.detail_of_cause c)
    | Ok (plan, tuples) ->
        let at = ref 0 in
        let total = ref 0 and sites = ref 0 and alone = ref 0 and multi = ref 0 in
        let seedable = ref 0 in
        Stdio.printf "site census [%s]: %d segments\n" label (List.length plan);
        List.iteri (List.zip_exn plan tuples) ~f:(fun i ((kind, n), (_, pre, _, _)) ->
            let start = !at in
            at := !at + n;
            match Ir.Schedule.segment_class kind with
            | `Zeros | `Solo -> ()
            | `Normal -> (
                match products pre with
                | [] -> ()
                | ps ->
                    let site =
                      Option.map (Autotune.detect_matmul_canonical pre) ~f:(fun (s, _, _) ->
                          s.Autotune.m_d)
                    in
                    total := !total + List.length ps;
                    if List.length ps > 1 then Int.incr multi;
                    let items =
                      List.map ps ~f:(fun (stmt, tn, depth) ->
                          let is_site = Option.exists site ~f:(phys_equal tn) in
                          if is_site then Int.incr sites;
                          let alone_site =
                            (not is_site)
                            && Option.is_some
                                 (Autotune.detect_matmul_canonical { pre with LL.llc = stmt })
                          in
                          if alone_site then Int.incr alone;
                          Stdlib.Format.asprintf "%a%s(%d,d%d)" Tn.Debug_name.pp (Tn.debug_name tn)
                            (if is_site then "*" else if alone_site then "+" else "")
                            (Tn.num_elems tn) depth)
                    in
                    (* The search's seed list for the segment, as its per-segment seeding sees
                       it. *)
                    let seeds =
                      List.length
                        (Autotune.sketch_seed_params ~is_gpu:true ~is_cpu:false ~limits pre
                        @ Autotune.coalesced_seed_params ~is_gpu:true ~is_cpu:false ~limits pre)
                    in
                    if seeds > 0 then Int.incr seedable;
                    if List.length ps > 1 || Option.is_none site then
                      Stdio.printf "  seg%d u%d n%d seeds=%d: %s\n" i start n seeds
                        (String.concat ~sep:" " items)));
        Stdio.printf
          "site census [%s]: %d product accumulations, %d their segment's site, %d more sites \
           alone, %d multi-product segments, %d product segments the search seeds\n\
           %!"
          label !total !sites !alone !multi !seedable
  in
  one ~label:"default" ~arity_cuts:false ~fold_zeros:false ~min_parallel:None;
  one ~label:"default arity_cuts" ~arity_cuts:true ~fold_zeros:false ~min_parallel:None;
  one ~label:"search" ~arity_cuts:false ~fold_zeros:true ~min_parallel:(Some 1);
  one ~label:"search arity_cuts" ~arity_cuts:true ~fold_zeros:true ~min_parallel:(Some 1)
